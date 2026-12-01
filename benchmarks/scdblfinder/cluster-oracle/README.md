# scDblFinder 1.28.0 cluster sampling and createDoublets oracles

合成数据：40 genes × 120 cells，A/B/C 各 40 cells；矩阵 seed=1，原生 scDblFinder seed=42，returnType="counts"，不评分。默认请求 1500 artificials（ordinary 请求 1350，metacell 请求 150）。仅适用于已核验的 1.28.0 函数体位置（trace 的 at= 行号依赖函数体；getCellPairs/getArtificialDoublets/.getMetaCells 在 1.20.2→1.28.0 间未变，fixture 已用 1.28.0 重跑）。

运行（从仓库根目录）：

```bash
R="$SCTIDY_RSCRIPT"
F=benchmarks/scdblfinder/cluster-oracle/fixture
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
$R --vanilla benchmarks/scdblfinder/cluster-oracle/exporter.R $F
$R --vanilla benchmarks/scdblfinder/cluster-oracle/exporter_create.R $F
cp -a $F/. tests/fixtures/scdblfinder/cluster-oracle/fixture/
python -B -m pytest tests/test_scdblfinder_cluster_oracle.py -q
```

Provenance：复用 `/tmp/scdbl-cluster-oracle-67721/` 已验证 exporter 与 verify_native_capture 方法；`.getMetaCells` 在同一次 trace 的 at=5 捕获真实局部成员，exit 重算 mu 并强制 max_abs_diff==0。getCellPairs/getArtificialDoublets 使用 exit capture；on.exit untrace 三个函数，包括异常路径。没有重新抽样成员，没有修改安装包。JSON 保存原生 mu、局部 cell ID/cluster、1-based 成员/pair 索引及确定性 triplet i<j<k 祖先；CSV 保存完整合成输入和成员表。

Python fixed_members 使用相应输入矩阵的 0-based 行索引，按 pools 顺序、每 cluster 内 metacell 顺序提供；simulate 分别接受 metacell/triplet 两组（均映射到 trimmed tx）。回放逐成员、祖先一致；mu 浮点容差 1e-14。当前 fixture trimming 逐 cell 一致。每 cluster metacell 数、成员数公式、无放回、R pair 回放各 kind 数量严格断言（ordinary=1152、metacell=12、triplet=1）。

独立 RNG 抽 pair 后去重影响 ordinary 数量；Python 自由采样仅检查每 origin 分布（5% 或 3 对容差）和 ordinary 总量（5%），不声称逐 pair 一致。metacell/triplet 总量严格相等。未改变 trimming、quota 或默认随机路径；score/call 跨语言 parity 不保证。R 原生有一条低 read counts 警告（合成 fixture），不是科研数据验收。

## createDoublets 回放（`exporter_create.R`）

30 genes × 24 cells、3 cluster、40 个跨 cluster pair，`set.seed(7)` 后调用安装的 `createDoublets(adjustSize=halfSize=resamp=0.25)`；重放其 `sample.int` 序列得到 adjusted/halved 子集，并用环境中 `rpois`/`as.integer` 映射为恒等的函数副本取得 Poisson 前均值 → `create_doublets.json`（当前 4 个 pair 同时被调整与减半）。`test_create_pairs_replays_r_create_doublets` 注入 R 的子集与 Poisson 抽样，断言 Python `create_pairs` 的 Poisson 前均值与最终计数与 R 一致（1e-12），且调整后的均值不同于简单相加。R 的尺寸调整对因子向量做列主序循环（基因 g、调整 pair j 用 `factor[(j*G+g) mod m]`），Python 按 R 的实际计算复现。
