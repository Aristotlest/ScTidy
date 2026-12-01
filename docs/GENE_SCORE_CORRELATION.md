# 基因集评分相关性

## 范围

对应 R 的 `calculate_seurat_gene_score_correlation` 业务合同，但输入为 AnnData／ScTidyObject，不伪装成 Seurat assay 接口。复用现有 `ucell_scoring.add_ucell_score`，一次调用 vendored pyUCell 后端计算两套无方向基因集评分；没有在本模块重写 UCell 排名算法。后端已按 R UCell 打补丁（零值 tie 块排名、float64 评分，见 [UCELL_SCORING.md](UCELL_SCORING.md)）。计算与绘图分开，不改输入对象，不自动保存任何结果。

本模块默认 Spearman，也支持 Pearson。可按一个 metadata 列（例如 celltype）分别计算，并按 sample 列计算样本均值及跨样本相关性。没有网络构建、全基因集两两筛选、条件差异或重复测量模型。

## 使用

在项目根目录或安装 ScTidy 后运行；依赖沿用已有 anndata、NumPy、pandas、SciPy、pyUCell、plotnine，无新增依赖。

```python
from sctidy.gene_score_correlation import calculate_gene_score_correlation
from sctidy.gene_score_correlation_plotting import plot_gene_score_correlation

result = calculate_gene_score_correlation(
    adata,
    gene_vec1=['CD3D', 'CD3E', 'TRAC'],
    gene_vec2=['IL7R', 'CCR7', 'TCF7'],
    score_names=['T_cell', 'Naive_T'],
    source='layer:counts',
    groupby='celltype',
    sample_column='sample_id',
    correlation_method='spearman',
    max_rank=1500,
)
cell_table = result['correlation']
sample_table = result['sample_correlation']
cell_plot = plot_gene_score_correlation(result, plot_n_columns=2)
sample_plot = plot_gene_score_correlation(result, sample_level=True, plot_n_columns=2)
```

基因 ID 必须和所选表达来源的 feature IDs 一致；不自动转换 SYMBOL/Ensembl。
`source` 使用已有的 `'X'`、`'raw'` 或 `'layer:<key>'`，不是 assay。默认 X 仅适用于有限非负矩阵；若 X 已中心化，应显式选择 counts／非负 lognorm layer。raw 使用自身特征轴。`max_rank` 自动封顶到所选来源的基因数；若基因集大小与 cutoff 造成无效 U 统计量分母，现有 adapter 会明确报错，不返回伪造分数。

可直接使用薄门面 `obj.CalculateGeneScoreCorrelation(...)`，返回同一个结果合同。启用现有 pipeline compiler 后可使用 `adata >>> calculate_gene_score_correlation([...], [...], ...)`；无需新建 pipeline 框架。

已有 GSVA／UCell 等评分无需重算：

```python
from sctidy.gene_score_correlation import correlate_gene_scores
result = correlate_gene_scores(
    score_table,  # 每行一个细胞；含唯一字符串 barcode、两列评分及 metadata
    score_names=['Program_A', 'Program_B'],
    groupby='celltype', sample_column='sample_id',
    correlation_method='pearson',
)
```

预计算评分允许负值；评分列必须为实数数值型。相关性接口不重新评价评分算法或基因集方向。

完整自包含合成示例：[examples/gene_score_correlation_example.py](../examples/gene_score_correlation_example.py)。从项目根目录执行：

```bash
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg \
python -B examples/gene_score_correlation_example.py
```

## 结果

返回命名 dict：

- `cell_scores`：barcode、全部原始 metadata 和两列评分，保留原细胞顺序、类别 dtype、缺失值及有效 0；返回的普通嵌套 metadata 也与输入脱离。
- `correlation`：可选分组列、`n_cells`、`correlation`、`r_squared`、`p_value`、`reason`。
- `sample_scores`：可选分组、样本、有效配对细胞数、两列样本均值；未传 sample_column 时为 None。
- `sample_correlation`：以有效样本数 `n_samples` 为支持量的同结构相关性表；未传 sample_column 时为 None。
- `parameters`：方法、分组、样本和评分列；新评分入口另外记录 source、requested/effective max rank、backend 与固定的 skip/average 语义。
- `gene_sets`：仅新评分入口返回 requested、used、missing、overlap。基因集内去重；缺失基因排除并警告；两套基因集重叠保留并警告，不偷偷删除。

没有额外 ok/status 列。成功结果 reason 为 None；少于 3 个有限配对或某一评分恒定时，统计值为 NA，reason 说明原因。

## 统计与图的读法

- 只使用两列都有限的同一批细胞计算相关性及样本均值；NaN/inf 不补 0。无有效配对的样本均值为 NA，并保留 n_cells=0。
- 缺失 group/sample 的细胞保留在完整表中，只从相应汇总中排除，并警告。未观察到的分类水平不人为生成汇总行。
- 每个样本均值等权，不按细胞数加权；celltype 内不同样本细胞数不平衡不会自动变为样本权重。
- 样本均值按 R `mean()` 算法计算（long double 顺序累加，再做一次修正），使离散 UCell 评分产生的精确并列（相同样本均值）与 R 一致地保留到 Spearman 样本相关中。`sample_scores` 行顺序与 R 相同：先按分组列、再按样本列，在有效细胞中按首次出现顺序嵌套排列。
- R oracle（`tests/test_ucell_r_oracle.py`，参考 R 4.6.2 环境的 UCell 2.18.0）：细胞评分、样本均值、细胞级和样本级 correlation/r²/p 均一致（评分 1e-12，相关表 1e-9）。
- 细胞级 p 只是 nominal 描述性检验，不作为独立生物学重复的证据。样本级解释要求 sample_column 对应适当独立生物学单位；重复患者／配对测量需另用相应模型。
- Spearman 使用 average ties 和 SciPy 的渐近 t 近似 p，接近 R `cor.test(..., exact=FALSE)` 的业务合同；小样本 p 需谨慎，不宣称完整 R/UCell 逐点等价。p_value 为双侧原始 p，不自动作多重检验校正。
- `r_squared` 始终为同一批观测的 Pearson r²，即带截距一元线性拟合 R²，**不是 Spearman rho²**。Spearman 图标 rho+p；Pearson 图标 R²+p；原始表保留带方向的 correlation。
- 灰点是细胞或样本均值；红线只是无置信带线性视觉趋势，不是 Spearman 模型。不可定义组标 NA、不拟合线。绘图读取已有统计量，不重算评分或相关检验。
- 重叠基因、共享表达排名和细胞群混合本身都可能造成相关性；相关性不代表因果。

## 验证边界

合成专项覆盖 dense/CSR/CSC、layer/raw、官方 pyUCell 单次调用对照、SciPy 数值和独立秩定义核验、配对缺失、有效 0、不同样本细胞数、恒定／空结果、嵌套 metadata 不变、门面、`>>>` 与实际绘图。
没有运行真实科研数据，也没有重新运行 R UCell 端到端参考；不是完整项目 suite 或全平台发布验证。
