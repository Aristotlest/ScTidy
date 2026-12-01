# Feature Annotation (基础流程第 2 项)

`annotate_sc_features(data, *, species, from_type='auto', strip_ensembl_version=False, qc_feature_sets=None, overwrite=False, inplace=False)` 只使用随源码提供的内部 SQLite 数据库。species 必须为 `hsa`/`human` 或 `mmu`/`mouse`。原始 `var_names` 是 ID；不从其他列推断，不重命名 ID，不在线更新。旧 GTF、DataFrame、symbol-column 和显式数据库路径参数已撤销，传入会由 Python 报 `TypeError`。

普通 AnnData 输入默认返回独立 AnnData；ScTidyObject 输入默认返回独立 wrapper。`inplace=True` 原位更新并返回同一输入。仅主 `var` 的 `gene_symbol/gene_label/qc_mt/qc_ribo/qc_hb` 和最新 provenance 更新，counts、layers、raw（含 raw.var）、obs、obsm/obsp、feature ID 与顺序不变。数据库位于模块目录 `annotations/hsa.sqlite` 或 `mmu.sqlite`，与 cwd 无关；缺失时明确 `FileNotFoundError`，不 fallback。查询只读 SQLite，不调用 R、不联网、不下载。

低层 `convert_gene_ids` 支持 ENSEMBL、ENTREZID 与当前数据库 canonical SYMBOL；auto 先按 canonical SYMBOL、再按符合物种格式的 Ensembl 或数字 Entrez 识别，不做 arbitrary ID 或 alias 扩展。`strip_ensembl_version=True` 仅对物种匹配的 Ensembl gene ID 查询 normalized 索引，不改原 ID；默认精确匹配。碰撞候选按库顺序保留并去重。每个 feature 恰有一个不同候选时 `gene_symbol` 为 SYMBOL，多候选为 NA。未映射 `gene_label` 是原始 ID；歧义为 `旧ID_A;旧ID_B`；若 SYMBOL 被当前另一 feature 使用，标签为 `旧ID_SYMBOL`；其余标签是 SYMBOL。labels 不用于 QC。

## Marker 与绘图显示衔接

原始 `var_names` 始终用于表达匹配、计算与 marker 结果的 `feature` 主键。`gene_symbol` 是注释，`gene_label` 是显示文本，均不代替 ID。`find_all_markers(..., gene_symbol_column='gene_symbol')` 仅显式使用既有 symbol 注释（`method='scanpy'` 时 QC 名称按 symbol 匹配；两种 method 均追加 `gene_symbol` 列），仍要求自然 log1p source；其 raw source 必须与主 feature 轴一致，不能用于独立 raw 轴。

`sc_dotplot.prepare_seurat_dotplot` 与 `visualization.plot_feature` 可显式传 `feature_label='gene_label'`（或其他字符串列）；默认 `None` 保持原 ID 显示。标签从所选 source 的 `var` 读取：X/layer 使用主 var，raw 使用 raw.var，绝不借主轴标签填 raw。缺列明确报错；缺失/空白值退回原 ID，非字符串非缺失值拒绝。当前请求内重复显示文本追加 ` [原ID]` 以区分位置，不合并表达或图点，不写回列。中文文本原样保留，实际字形取决于调用方选用的字体，不自动修改全局字体。

目前仅覆盖上述三个绘图入口；clustree 绘图展示 cluster 而非 feature，未修改。其他绘图不暗示支持该参数。原有注释碰撞保护不变，不自动注释、不猜物种、不覆盖用户列。独立 raw 轴可用于这些表达绘图，但需调用方显式准备自己的 raw.var 注释；高层注释仍只更新主 var。

线性小教程：[feature_labels_linear.py](../examples/feature_labels_linear.py)。使用合成稀疏 counts → 显式内部 human SQLite 查询 → QC → 明确 log1p 层 → 探索性 marker → 实际 plotnine 渲染，并断言原 ID、counts、原 metadata 保留；不保存图或数据。这不是生物学重复层面的差异推断。

## 完整合成流程

以下代码直接使用随源码提供的内部 human SQLite 数据库，不需要路径参数；counts 完全合成，不读写 h5ad。

```python
import pandas as pd
from sctidy.object_io import create_sc_object
from sctidy.sc_features import annotate_sc_features

counts = pd.DataFrame(
    [[3, 2, 1], [0, 1, 0]],
    index=['cell-1', 'cell-2'],
    columns=['ENSG00000141510', 'ENSG00000198727', 'ENSG_NOT_IN_DATABASE'],
)
obj = create_sc_object(counts)
annotated = annotate_sc_features(obj, species='human')
print(annotated.features[['gene_symbol', 'gene_label', 'qc_mt', 'qc_ribo', 'qc_hb']])
```

`ENSG00000141510` 查询为 TP53；未知 ID 保留原 ID 标签和 NA symbol。wrapper 方法 `ScTidyObject.AnnotateScFeatures` 调用同一实现。

QC flags 为 float64：1.0 命中，0.0 有唯一 symbol 但未命中，NA 未映射。自定义 feature-ID set 优先，按原 ID 精确匹配，空集表示全零；不同集合可重叠。Human/mouse 规则大小写严格，是 symbol 启发式而非 biotype 或参考基因组证明。规则及数据库来源版本写入 registry。

view 原位写、backed 与 lazy 输入拒绝。`overwrite=False` 遇到任一输出列或既有记录即拒绝；原位模式先完成普通校验、内部库查询和输出准备，再提交。输入参数无效（包括 species）在数据库读取前失败。结果可由调用方自行保存；本 API 不保存文件。

参见 [API_REFERENCE.md](API_REFERENCE.md)、[OBJECT_IMPORT.md](OBJECT_IMPORT.md)、[SC_INPUT_CHECK.md](SC_INPUT_CHECK.md) 与 [GENE_ANNOTATION_DB.md](GENE_ANNOTATION_DB.md)。

## 规则与输入约束细节

规则版本 `symbol-heuristics-2`；物种接受 `human`/`hsa` 或 `mouse`/`mmu`，QC 内部统一 human/mouse。正则大小写严格：human mt `^MT-`，ribo `^(?:RP[SL][0-9]+(?:A(?:L)?|B|C|D)?|RPLP[0-2]|RPSA)$`；mouse mt `^mt-`，ribo `^(?:Rp[sl][0-9]+(?:a(?:l)?|b|c|d)?|Rplp[0-2]|Rpsa)$`。这些是 symbol 启发式，不是权威 biotype 注释。

Human Hb 清单：HBA1、HBA2、HBB、HBD、HBE1、HBG1、HBG2、HBM、HBQ1、HBZ。Mouse：Hba-a1、Hba-a2、Hbb-bs、Hbb-bt、Hbb-b1、Hbb-b2、Hbb-y、Hbb-bh1、Hbb-bh2、Hbz、Hba-x、Hbq1。清单不保证完整。

`qc_feature_sets` 必须为 dict，键仅 mt/ribo/hb，值为唯一、非缺失、非空白字符串 ID 序列（不能是单个字符串）；未知 ID 拒绝，不同 set 可重叠。自定义 set 不触发删除、重命名或隐式 symbol 填充。`overwrite/inplace/strip_ensembl_version` 必须为 Python bool。registry root 与本项记录必须为 dict；覆盖时只替换五个输出列和本项记录，保留其他 registry/schema/source/defaults/未知键，不伪造 counts 来源。常规预检、SQLite 查询、标签与 QC 构建均发生在 inplace commit 前。

默认复制通过 AnnData.copy 隔离普通嵌套 uns，并使用既有 metadata helper 隔离 obs/var/raw.var 中的普通嵌套对象；不承诺任意自定义对象的隔离。输出 gene_symbol 为 object 字符串与 np.nan，flags 统一 float64；AnnData h5ad writer 可能将字符串列转为 categorical，读回保留值与缺失。
