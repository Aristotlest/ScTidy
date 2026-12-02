# 有序时间轨迹的 fuzzy c-means

```python
from sctidy.timecourse_analysis import run_mfuzz
result = run_mfuzz(expression, n_clusters=3, m=None, random_seed=123,
                   min_membership=0.6, memory_budget_mb=512)
```

`expression` 是独立 pandas DataFrame，行 genes、列 ordered timepoints。每个时间点一列，严格沿用输入列顺序，不按名称排序，不根据时间间隔加权。ID 必须非空、非缺失且唯一；不接受 MultiIndex。生物学重复须在上游依据设计明确聚合并保留样本支持，本函数不将重复样本当作新时间点，不提供 DE、配对建模或因果推断。

零和负值是有效观测。拒绝 NA/inf、bool、complex、非数值列，不插补或将缺失变零。样本 SD (ddof=1) 不大于 `min_std` 的行显式排除，`min_std=0`（默认）即只排除常量行（含全零）；保留行按 `(x - mean(x))/sd(x, ddof=1)` 标准化。至少两个时间点，`2 <= n_clusters < 保留基因数`。

## 方法与参考差异

使用成熟 `scikit-fuzzy==0.5.0` 的 `skfuzzy.cluster.cmeans`，不是 k-means，不自研优化器。不扫描或选择最佳 C。`m=None` 使用所供 R 参考的 Schwämmle–Jensen 公式（N 为排除后的基因数，D 为时间点数）：

```text
m = 1 + (1418/N + 22.05) * D^(-2)
      + (12.33/N + 0.243) * D^(-0.0406 * log(N) - 0.1134)
```

m 必须有限且 >1。浮点溢出/下溢（含后端 membership power 下溢）报错，不静默 clip 或更换 m。标准 FPC 是 `sum(u**2)/N`，范围 `[1/C, 1]`；**不沿用 R :288–297 的 `mean(max(u))/(C-1)`，该式并非标准 FPC**。实现保留所有保留基因的表达和完整软 membership，不只保留 core。不保证与 R/e1071 逐值、标签一致；cluster 标签为后端顺序的 1-based ID，不具有跨 seed 身份保证。

## 单个 named dict

| key | 内容 |
|---|---|
| `expression` | 所有保留基因原尺度 float64 表，genes × ordered timepoints |
| `standardized` | 同轴样本 SD 标准化表 |
| `membership` | genes × C 完整软隶属度，列为 1-based cluster |
| `clusters` | 每基因 `cluster/membership/is_core` |
| `centers` | C × ordered timepoints 标准化空间中心 |
| `core_genes` | 仅 argmax 所属簇且 membership **严格 >** min_membership 的 `cluster/membership` 表 |
| `cluster_summary` | 每簇 `cluster/n_genes/n_core_genes` |
| `excluded_features` | 排除的 feature ID 与 `reason`（`constant` 或 `sd <= min_std`） |
| `parameters` | `cluster_count/min_std/min_membership/fuzzifier/random_seed` |
| `diagnostics` | m/来源、标准 FPC、seed、iterations、converged、objective 历史、后端版本、轴和资源估计 |

argmax 并列固定取后端第一簇。阈值是有限 `[0,1]`，无自动筛基因。membership 有限、位于 `[0,1]` 且逐基因和为 1，否则报错。

## 资源、复现与收敛边界

`random_seed` 为 `[0, 2**32-1]` 整数；实际传给 backend，重复 seed 可复现同输入。后端使用 NumPy 全局 RNG，调用前状态在成功和异常时均恢复；不使用 Python random。并发线程不得同时消费 NumPy 全局 RNG。本函数不修改输入，不创建临时文件，不自动保存、绘图或写回 AnnData；`inplace` 不适用。

`memory_budget_mb=512` 单位 MiB，可覆盖。密集转换/复制前依据未过滤尺寸估计 float64 数组、FCM 距离/隶属度工作区、输出及 objective 历史：`8*(12*N*D + 24*N*C + 6*C*D + 4*maxiter + 12*N)` bytes。这是合理保守数组估计，不是 RSS 硬上限，不包含 pandas 标签、解释器及依赖开销，不承诺防止 OOM。

`error=1e-5`、`max_iter=1000`（后端 `maxiter`）原样传递。后端未返回最终停止差值；当 `iterations == max_iter`，保守地设 `converged=False`、`convergence_status='iteration_limit_unverified'` 并发出 RuntimeWarning（即使最后一轮恰好满足容差也不认证成功）。其余原生数值问题直接报错，不返回伪成功。

合成线性示例：`notebooks/timecourse_validation.ipynb`。这是软件与数值契约验证，不是真实生物学结果验证。
