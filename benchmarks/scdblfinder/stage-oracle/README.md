# scDblFinder 1.28.0 stage oracles

验证 Python 阶段与真实 scDblFinder 1.28.0（R 4.6.2，Bioconductor 3.24，xgboost 3.4.2.1，BiocNeighbors 2.8.0）的数值一致性。确定性阶段逐点比较；随机阶段用 R 自己的中间结果注入 Python 后比较输出。**不声称端到端 score/call 逐位 parity**；全流程一致性见 `../r128-comparison/`。

## 固定输入（`generate_inputs.py`，seed=20261120）

- `cxds_counts.csv`：60 genes × 50 cells（R 的 genes×cells 方向），前 40 列为 real，后 10 列为 real 对之和的 artificial；`cxds_meta.json` 记 `nreal=40, ntop=500`。
- `threshold_input.json`：固定 50 维 score、`include`（仅 real）、共享阈值网格 `ths_grid`，五组 `(dbr, dbr_sd=0.5*dbr+0.025, stringency, importance)` case（importance 1/1/1/0.5/0.25，覆盖 1.28.0 的 `decayDbr`）。

## 捕获（只读调用安装包，不改包）

- `exporter.R`：`cxds2(x, whichDbls, ntop)` → `cxds_score.csv`；`.optimThreshold(d, dbr, dbr.sd, ths=grid, stringency, dbr.importance)` → 每阈值 `FNR/FPR/dev/cost`，并记 `optimize()` Brent 最优 `brent_threshold`。单 cluster ⇒ `eFN=0`。
- `exporter_efn.R`：固定多 cluster 表（60 real / 3 cluster，24 个 `rDbl.*` + 16 个 `dbl.*`，`set.seed(20261121)`），记录 `eFN` 与 stringency 0.5/0.7 全网格代价 → `threshold_efn.json`。
- `exporter_brent.R`：R `optimize()`（R 4.6.2 `Brent_fmin`）在 9 个固定函数（单峰、多峰、阶梯常数、常数、含 NaN）上依次求值的全部横坐标与最小值（C99 十六进制浮点），以及 `.optimThreshold` 在 `test_scdblfinder_stable_oracle.py` 玩具表上的阈值 → `brent_oracle.json`。
- `exporter_donorm.R`：确定性整数算术构造的 40 genes × 50001 / 50000 cells 计数矩阵（Python 端逐位重建），调用 `.defaultProcessing(e, dims=10)`，`trace()` 记录 scDblFinder `logNormCounts` 调用次数与 `calculatePCA` 输入是否为原始计数、PC 标准差与前 300 个细胞的 PC → `donorm_oracle.json`。
- `exporter_pipeline.R`：固定合成矩阵（400 genes，3 型 × 60 cells + 20 个植入异型双细胞），一次原生 `scDblFinder(clusters=NULL, dbr=0.1, nfeatures=100, artificialDoublets=300, dims=20)`，`trace()` 捕获 selFeatures（random/cluster）、人工双细胞、logNormCounts 与 PCA、kNN 特征表、每轮 `.xgbtrain` 训练行/起始分数/importance、每次 `.optimThreshold` 输入与阈值、最终 table → `pipeline_*.csv.gz` 与 `pipeline_oracle.json`。若任一轮未排除细胞或出现 "training iteration failed" 警告则导出失败。当前 fixture：3 轮分别排除 30/28/31 个，298 个人工双细胞，无警告。

## 运行（仓库根目录）

```bash
R="$SCTIDY_RSCRIPT"
F=benchmarks/scdblfinder/stage-oracle/fixture
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B benchmarks/scdblfinder/stage-oracle/generate_inputs.py $F
$R --vanilla benchmarks/scdblfinder/stage-oracle/exporter.R $F
$R --vanilla benchmarks/scdblfinder/stage-oracle/exporter_efn.R $F
$R --vanilla benchmarks/scdblfinder/stage-oracle/exporter_pipeline.R $F
$R --vanilla benchmarks/scdblfinder/stage-oracle/exporter_brent.R $F
$R --vanilla benchmarks/scdblfinder/stage-oracle/exporter_donorm.R $F
cp -a $F/. tests/fixtures/scdblfinder/stage-oracle/fixture/
python -B -m pytest -q \
  tests/test_scdblfinder_stage_oracle.py tests/test_scdblfinder_pipeline_oracle.py \
  tests/test_scdblfinder_donorm.py tests/test_scdblfinder_stable_oracle.py
```

## 断言

`tests/test_scdblfinder_stage_oracle.py`：
- `_cxds` ↔ `cxds2`：`rtol=atol=1e-9`。
- 代价函数 ↔ `.optimThreshold`：五 case × 全网格 `FNR/FPR/cost` 逐点 `abs=1e-12`；产品 `_threshold`（R `optimize()`/`Brent_fmin` 精确移植）返回值与 R `brent_threshold` 逐位相等，该点 FNR/FPR/cost 等于 R 网格对应平台值。
- eFN>0：`expected_fn` 相对误差 1e-12，阈值与 R 逐位相等，阈值处 FNR/FPR/cost `abs=1e-12`。

`tests/test_scdblfinder_donorm.py`：
- `_brent_fmin` 与 R `optimize()` 的求值序列、最小值逐位相等（默认 `tol = .Machine$double.eps^0.25 = 2^-13`）；阶梯函数上与 R 一样停在局部平台。
- 尺寸分支：合并行数 50000 → `logNormCounts`，50001 → 原始计数（与 R trace 一致）；PC 标准差 `rtol=1e-10`、前 300 细胞 PC |相关| ≥ 1-1e-10（irlba vs ARPACK，实测约 1e-13）。
- `_score_library` 在 40000 real + 10001 artificial 时把原始计数送入 PCA。

`tests/test_scdblfinder_pipeline_oracle.py`：
- selFeatures random/cluster 顺序完全相同；logNormCounts `≤1e-12`（相对），lsizes/nfeatures/nAbove2 精确，cxds `1e-9`。
- 以 R 的 PCA 计算 kNN 特征 `rtol=1e-10`（含 R 对 `weighted` 的列主序向量循环，见 `docs/SCDBLFINDER.md`）；PCA 前 10 个成分与 irlba 的 |相关| ≥ 0.999。
- 每轮：importance、dbr.sd、xgboost 参数、首轮起始分数、校正后 dbr、给定 R 分数与阈值时的排除集合完全相同；给定 R 分数时 Python 阈值与 R 逐位相等。
- 最终阈值：训练掩码相同、阈值与 R 逐位相等，调用 `score >= threshold`。

固定装置缺失时测试自动 skip。
