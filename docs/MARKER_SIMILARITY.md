# Marker similarity

```python
from sctidy.marker_similarity import compare_marker_sets
result = compare_marker_sets(query, reference, background=common_tested_genes,
                             adjusted_p_value_cutoff=0.01, min_fraction=0.25, top_n=10,
                             min_shared_genes=3)
```

这是两张 marker 表的**描述性相似度**，不做自动细胞注释、不返回 p 值/FDR，不作患者、细胞重复或来源推断。不调用 ORA，不修改输入、不保存文件、不绘图。

## 输入和背景

两侧均为 pandas DataFrame，必需规范列为 `cluster, gene_id, adjusted_p_value, pct_1, pct_2, avg_log2_fc`，与 `find_all_markers(method='seurat')` 输出列同名，可直接传入；额外元数据不参与计算且不修改。不会猜测列名。其他来源的表须由调用者明确 rename 到上述列名；两种 method 的数值定义不同（见 [MARKERS.md](MARKERS.md)），比较时须注明所用 method。若只传 top 截断表，必须披露，不能称为完整 marker 集。

`cluster/gene_id` 是非空字符串；字面 `NA`、`001` 原样保留。每侧 `cluster×gene_id` 重复直接拒绝（即使最终会过滤）。数值字段须为实数；adjusted_p_value/pct_1/pct_2 在 [0,1]，avg_log2_fc 允许负数和有效 0。bool、complex、Inf、数字字符串拒绝；数值 NA 行排除，支持表明确逐字段原因，不填 0。

`background` 必须显式提供两次 marker 检测**共同可检验基因**的有限、有长度集合，非空字符串 ID，重复去重，精确匹配，不转换大小写或物种。拒绝单个字符串、字典、无长度生成器。背景来源由调用者负责，函数不能验证真实 tested-gene 来源；不把 marker 并集冒充背景，也不将背景用作推断分母。先限制背景，再按严格 `p_val_adj < adjusted_p_value_cutoff` 和 `pct_1 > min_fraction` 筛选，不附加正 FC 筛选。

## 定义与边界

每个原始 query group × reference group 均输出，筛后空组保留。query 按首次出现顺序；每个 query 内 composite 降序、NA 末尾，同分保持 reference 首次出现顺序。空输入表（零原始组）得到零行 Cartesian 结果，仍有固定列。

- `jaccard_raw = intersection / union`。一侧空或零交集为合法 0；两侧空为 NaN，`jaccard_reason=both_empty`。
- `spearman` 使用 SciPy `spearmanr`，先按 gene_id 键匹配共同基因 avg_log2_fc；`weighted_raw = spearman × common/min(query_size,reference_size)`。common < `min_shared_genes`（默认 3，须为正整数）时 `weighted` 为 0、`spearman` 为 NaN，原因 `shared_below_minimum`；不能解释为支持零相关。任一侧共同基因 FC 常量时 `spearman` 为 NaN、`weighted` 为 0（R `cor()` 对常量向量给 NA，helper 保留 0），原因 `constant_common_log2fc`；其他非有限 rho 为 0，原因 `nonfinite_correlation`。真实负相关、零相关保留。
- `top_match_raw`：按 `abs(pct_1-pct_2)` 降序，同分按各侧原始输入顺序稳定取前 top_n。两侧 top 的交集数除以**固定 top_n**，不是实际集合大小；默认 10，空集给 0。
- `jaccard/weighted/top_match` 各自先 round 到 3 位，再对三项均值 round 到 3 位，得到 `composite_score`。任一项 NA 则 composite NA，不删除 NA 求均值。

舍入使用 NumPy ties-to-even；提供 raw 三项用于审计。参考 `r_scripts/havent_revised/marker_similarity_.R` 第 3–77 行，保留其公式但明确修正空组保留和无效值行为。没有执行 R oracle，不宣称 R/Python 逐位一致：非 tie 原语测试绝对容差 1e-12；3 位舍入在十进制半值/浮点邻域允许跨实现差 0.001（包括 composite），需用 raw 值核查，不能用此容差掩盖定义变化。

## 返回值

普通 named dict：

- `statistics`：pair、两侧 size、intersection/union、top_intersection、spearman、两个分量 reason、raw 三项、舍入三项、composite_score。intersection 同时是 common 支持量，不重复加列。
- `support`：每个原始输入行的 side、row_position（0-based 位置，不是原 index）、cluster、gene_id、in_background、included、reason。多个排除原因以分号串联。
- `parameters`：实际阈值、top_n、min_shared_genes、去重背景大小及未验证的来源声明、公式、方向和舍入规则。
- `diagnostics`：group_counts 的 raw/background/filtered 数量、pairs、estimated_working_mib 和预算说明。

## 规模与验证

只适用于小规模 marker 表。合计输入最多 1,000,000 行；背景最多 1,000,000 个输入 ID；Cartesian 最多 100,000 pairs。复制/构造结果前拒绝超限。额外预估：规范列 deep memory × 4 + 每输入行 512 bytes + 每 pair 2048 bytes，不得超过 512 MiB（1 MiB=2²⁰ bytes）。这是工作/输出前置估计，**不是硬 RSS 限制**，不覆盖无关 metadata、解释器、SciPy 内部开销或所有 Python 对象开销；原表已由调用者分配。无法依赖它作严格内存隔离。

合成测试：`tests/test_marker_similarity.py`，包含成熟 SciPy 直接 oracle、已知算例、严格边界/NA/背景计数、空组、常量/负值/零相关、feature 重排、stable top、固定分母、舍入排序、拒绝无效输入、前置预算、输入不变/无 IO，以及两项增量 inventory 检查。

Notebook：`notebooks/marker_similarity_validation.ipynb`，仅线性合成验证，主解释器实际执行。EMT signed-z 的真实签名与 EMT KS 的签名/方向/ties/有限样本语义仍是独立未关闭缺口，不在本函数内实现，也不等待它们才使用本函数。
