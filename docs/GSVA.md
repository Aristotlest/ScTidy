# Local GSVA

`gsva_analysis.run_gsva` is a thin adapter over GSEApy 1.3.2's native `gseapy.gsva.GSVA` implementation. It runs GSVA, not ssGSEA, and does not call R. R parity against `r_scripts/run_gsva.R` (GSVA 3.0.0) is a tested property of specific configurations; see the R oracle section below.

## Contract

- Input is a genes-by-samples `pandas.DataFrame` with at least two genes and two samples. Both axes must contain nonblank strings, and sample IDs must be unique. Duplicate gene IDs raise an error by default. With `duplicate_genes='first'`, the first row per ID is kept with a warning, as in R `run_gsva.R`. Gene IDs are matched exactly and case-sensitively; uppercase heuristics are disabled. Numeric object values are copied to float64.
- Values must be finite real non-booleans and nonnegative. `kcdf='Gaussian'` is for continuous/log-expression; `kcdf='Poisson'` requires nonnegative integer counts. Negative values are rejected before GSEApy, whose Poisson implementation otherwise silently clips them to zero.
- Gene sets are local mappings or GMT paths handled by the shared `_gene_sets` parser. Size bounds apply after exact intersection with the expression gene axis. GSEApy excludes a term containing the entire expression background, so such terms are excluded locally too; if no terms remain, `ValueError` is raised.
- `weight`, `mx_diff`, `abs_rnk`, size bounds, `random_seed` (unsigned 64-bit), and `n_jobs` are passed to the native backend; only `n_jobs=1` is supported in this release. Before construction, `weight` is bounded from the actual Rust rank range (`n_genes // 2`) and the largest eligible term: `weight * log(max_rank) + log(max_term_size)` must stay within `log(float64max)`. This prevents the native rank-power term sum from overflowing and silently altering ES. The backend receives `outdir=None`; there is no download, save, AnnData mutation, or fabricated inplace behavior.
- Gaussian mode preflights GSEApy 1.3.2's row standard deviation (`sqrt(sum((mean-x)^2)/(n-1))`) and bandwidth (`sd/4`). Rows whose intermediate squares, variance, or bandwidth underflow/overflow float64 are rejected rather than rescaled.
- Rows with constant values (min equals max, including all-zero rows) are discarded with a warning before scoring, as R GSVA's `.filterGenes` does for dense input (GSVA 2.0.7 and 3.0.0). Gene-set size bounds and the full-background exclusion are applied to the remaining genes. Fewer than two remaining rows raise `ValueError`. Before this rule, constant rows were passed to GSEApy and changed the ES of every gene set (by up to 0.02 in the synthetic oracle), not only of the sets containing them.
- Rows are passed to GSEApy in **reverse** order. GSEApy's Rust ranker gives tied values in earlier rows the lower rank, so reversing the rows reproduces R `colRanks(Z, ties.method="last")`. With few samples, the Gaussian kernel CDF saturates and produces exact ties. Without the reversal these ties changed ES by up to 0.045.
- Returns a copy of GSEApy's native long `res2d` table (`Name`, `Term`, `ES`).

Tests compare Gaussian and Poisson results to direct calls of the installed backend and cover input validation, exact IDs, object conversion, mutation isolation, empty eligibility, and pipeline composition.

## Continuous score comparison

```python
from sctidy.gsva_analysis import compare_score_conditions
comparison = compare_score_conditions(
    scores, sample_metadata=metadata, condition='condition',
    biological_unit='subject', reference='control', contrast='treated',
    design='paired',
)
statistics = comparison['statistics']
```

这里 `scores` 明确为 **pathways × samples** 的样本级有符号连续 GSVA score，
不是基因表达或细胞级重复。若来自 `run_gsva`，需显式
`long_scores.pivot(index='Term', columns='Name', values='ES')`，不猜轴。
metadata 以 sample ID 为索引，与 score 列集合完全一致，可重排；条件及生物学单位列显式指定。
不转换 ID，不把 literal `'NA'` 或 `'001'` 当缺失或数字，0 和负数有效。
若从文件读取元数据，应自行明确 `dtype` 和 `keep_default_na=False`，避免读入时损失标签。
不自动 log/normalize，不修改输入，不写文件或结果数据库。

- `design='independent'` 要求每个样本对应不同 biological unit，推断每条件至少 2 个单位；拒绝技术重复充当生物学重复。
- `design='paired'` 要求每个 subject 两条件各恰好 1 个样本；采用 `1 + C(subject) + effect` 固定 subject 设计，至少 2 个完整 subject。路径内缺失时只保留该路径的完整 pairs。不静默修补全局缺对。
- `reference`/`contrast` 是精确条件值；效应始终为 **contrast − reference**，是原始 score 均值差，不是 log fold change。
- `descriptive=True` 显式关闭全部推断，允许单样本条件；保留可算均值/差值，t/p/B/BH/df 为 NA。默认推断模式拒绝全局单样本条件；局部不足支持的 pathway 仍保留描述统计及 NA 推断。
- 使用项目内 vendored limma 移植 `sctidy._vendor.limma`（pylimma，GPL-3，见 `NOTICE.md`）：`lm_fit → contrasts_fit → e_bayes(trend=False, robust=False)`，不再依赖 inmoose，无 R 桥。
- 按相同有效样本 mask 分组，以完整子集分别 `lm_fit`/`contrasts_fit`；合并所有 eligible pathways 的系数、unscaled SE、sigma、残差 df 后只运行 **一次 eBayes**，共享方差 prior。
- 局部 NA 使各 pathway 残差 df 不同时，原 inmoose 0.8.1 后端的 prior（`df_prior`/`s2_prior`）与 R limma 不一致；vendored 后端与 R limma 3.62.2 `eBayes` 对同一合并 fit 的结果一致（独立设计 NA 合成用例：`df_prior=3.73486`、`s2_prior=0.284103`，前三个 moderated t 一致到打印精度）。因此含局部 NA 的结果相对旧版本会改变；无 NA 的 basic/paired/single 合成用例新旧后端差异 ≤ 9e-16。该 R 对照为一次性核查，不是自动 oracle 测试。
- 常数/全零 pathway 不过滤、不强制改为 NA；保留后端的零方差偏移警告和真实统计值，可能得到有限 p 值。全缺失或不足支持的 pathway 保留在结果中。
- BH 使用 `statsmodels.stats.multitest.multipletests(method='fdr_bh')`，校正单 contrast 下所有 **finite raw p** 的 family；NA 不参与校正。

单个命名 dict 返回 `statistics`（effect、两条件均值、残差 df、moderated t、p_value、fdr、B）、
`support`（有效样本数、paired 有效 pair 数、eligibility）、`design`（完整输入设计矩阵）、
`parameters`（对比定义、实际 prior、finite BH family size 等）。局部 NA 的设计按有效 mask 重建。
`eligible` 表示重复数支持，不等于显著或已经执行推断；descriptive 模式不拟合。
`memory_budget_mb=512` 按 MiB 在 dense 转换和后端之前检查工作内存估算，不是操作系统 RSS 硬上限。
验证 notebook：`notebooks/gsva_score_comparison_validation.ipynb`，只用明确标注的合成数据，不代表研究结果。

## R oracle (run_gsva.R, GSVA 3.0.0, limma 4.0.0)

All oracle data are synthetic. R runs in the `SCTIDY_RSCRIPT` environment (R 4.6.2, Bioconductor 3.24).

- `run_gsva` matches R ES within an absolute tolerance of 1e-12 in these cases:
  - Gaussian kernel, with `log_transform` TRUE and FALSE;
  - Poisson kernel, without ties;
  - Gaussian kernel with exact ties (5–6 samples with outliers);
  - Gaussian and Poisson kernels with a constant and an all-zero row (discarded on both sides);
  - `duplicate_genes='first'` (`tests/test_gsva_r_oracle.py`, `tests/test_gsva_groups_r_oracle.py`).
- GSVA 3.0.0 rewrote the R and C layers. On these dense inputs its scores equal GSVA 2.0.7 within the same 1e-12 tolerance; `rowNorm='auto'` selects ECDF for dense input, the previous behaviour. Sparse input, missing values, PLAGE and CLR row normalization changed in 3.0.0 but are outside this adapter.
- Boundary: under the Poisson kernel, *near* ties (gaps below 1e-12, caused by summation-order and `ppois` last-digit differences) can rank differently. In the diagnostic cases ES then differed by 0.006–0.015. This cannot be removed from the adapter.
- GSEApy excludes a term that covers the entire background, and so does this adapter. R behaviour for such terms was not compared.

### Multi-group comparison (`compare_gsva_groups`)

```python
compare_gsva_groups(gsva_scores, sample_metadata, comparisons, *, adjusted_p_value_cutoff=0.05,
                    sample_column='sample_id', groupby='groups_', pathway_column=0)
```

This is a port of R `compare_gsva_scores` (run_gsva.R). Input is in R shape: one pathway column (given by name or 0-based position) followed by sample columns. Extra metadata rows are ignored. Every score sample must appear in the metadata.

**Model:**
- Design is `~0 + group`, with levels in sorted order, and `comparisons` uses the bounded linear contrast grammar from `bulk_limma`.
- The fit is `lmFit → contrasts.fit → eBayes(trend=False, robust=False)`. Variance is pooled across all groups, so a single-sample group is allowed if the residual df is positive.

**Returns:** a dict with `df`, `fit`, `design`, `contrasts` and `sample_metadata`. `df` holds one table per comparison, with the following columns:
- `log_fc`, `ave_expr`, `t`, `p_value`, `fdr` (BH within each contrast; limma `P.Value`/`adj.P.Val`) and `log_odds` (limma `logFC`/`AveExpr`/`B`);
- `term_id` (R `Pathway`) and `regulation` (`up`/`down` when `fdr` is below the cutoff, by the sign of `log_fc`; otherwise `not_significant`), as in `bulk_limma`.

Each table is sorted by B descending with stable ties, matching `topTable(sort.by="B")`.

**Rejected inputs:** NA scores, duplicate pathway IDs, non-identifier group names and rank-deficient designs.

**R comparison:** with three groups (one of size 1) and the contrasts `B-A`, `(B+C)/2-A` and `C-B`, the statistics agree with R within rtol 1e-10. Row order (including tied B), Direction and Significant are identical.

The separate `compare_score_conditions` (two-condition independent/paired design) is unchanged.
