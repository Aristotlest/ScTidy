# scDblFinder 1.28.0 stage oracles

Checks numerical agreement between the Python stages and real scDblFinder 1.28.0 (R 4.6.2, Bioconductor 3.24, xgboost 3.4.2.1, BiocNeighbors 2.8.0). Deterministic stages are compared point by point; for random stages, R's own intermediate results are injected into Python and the outputs are compared. **No end-to-end bitwise score/call parity is claimed**; for whole-pipeline agreement see `../r128-comparison/`.

## Fixed inputs (`generate_inputs.py`, seed=20261120)

- `cxds_counts.csv`: 60 genes × 50 cells (R's genes×cells orientation); the first 40 columns are real, the last 10 are artificial, each the sum of a pair of real cells; `cxds_meta.json` records `nreal=40, ntop=500`.
- `threshold_input.json`: a fixed 50-element score, `include` (real only), a shared threshold grid `ths_grid`, and five `(dbr, dbr_sd=0.5*dbr+0.025, stringency, importance)` cases (importance 1/1/1/0.5/0.25, covering `decayDbr` in 1.28.0).

## Capture (read-only calls into the installed package; the package is not changed)

- `exporter.R`: `cxds2(x, whichDbls, ntop)` → `cxds_score.csv`; `.optimThreshold(d, dbr, dbr.sd, ths=grid, stringency, dbr.importance)` → `FNR/FPR/dev/cost` per threshold, and records the `optimize()` Brent optimum `brent_threshold`. Single cluster ⇒ `eFN=0`.
- `exporter_efn.R`: a fixed multi-cluster table (60 real / 3 clusters, 24 `rDbl.*` + 16 `dbl.*`, `set.seed(20261121)`); records `eFN` and the full-grid costs for stringency 0.5/0.7 → `threshold_efn.json`.
- `exporter_brent.R`: for R `optimize()` (R 4.6.2 `Brent_fmin`) on 9 fixed functions (unimodal, multimodal, step-constant, constant, containing NaN), all abscissae evaluated in order and the minimum (C99 hexadecimal floats), plus the threshold from `.optimThreshold` on the toy table in `test_scdblfinder_stable_oracle.py` → `brent_oracle.json`.
- `exporter_donorm.R`: a count matrix of 40 genes × 50001 / 50000 cells built with deterministic integer arithmetic (rebuilt bit-for-bit on the Python side); calls `.defaultProcessing(e, dims=10)`, and `trace()` records the number of scDblFinder `logNormCounts` calls, whether the `calculatePCA` input is raw counts, the PC standard deviations and the PCs of the first 300 cells → `donorm_oracle.json`.
- `exporter_pipeline.R`: a fixed synthetic matrix (400 genes, 3 types × 60 cells + 20 planted heterotypic doublets); one native `scDblFinder(clusters=NULL, dbr=0.1, nfeatures=100, artificialDoublets=300, dims=20)` run; `trace()` captures selFeatures (random/cluster), artificial doublets, logNormCounts and PCA, the kNN feature table, the training rows/starting scores/importance of each `.xgbtrain` round, the input and threshold of each `.optimThreshold` call, and the final table → `pipeline_*.csv.gz` and `pipeline_oracle.json`. The export fails if any round excludes no cells or a "training iteration failed" warning appears. Current fixture: the 3 rounds exclude 30/28/31 cells, 298 artificial doublets, no warnings.

## Run (repository root)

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
  tests/qc/test_scdblfinder_stage_oracle.py tests/qc/test_scdblfinder_pipeline_oracle.py \
  tests/qc/test_scdblfinder_donorm.py tests/qc/test_scdblfinder_stable_oracle.py
```

## Assertions

`tests/qc/test_scdblfinder_stage_oracle.py`:
- `_cxds` ↔ `cxds2`: `rtol=atol=1e-9`.
- Cost function ↔ `.optimThreshold`: five cases × full grid, `FNR/FPR/cost` point by point at `abs=1e-12`; the value returned by the production `_threshold` (an exact port of R `optimize()`/`Brent_fmin`) is bitwise equal to R `brent_threshold`, and FNR/FPR/cost at that point equal the matching plateau value on the R grid.
- eFN>0: `expected_fn` relative error 1e-12, threshold bitwise equal to R, FNR/FPR/cost at the threshold `abs=1e-12`.

`tests/qc/test_scdblfinder_donorm.py`:
- The evaluation sequence and minimum of `_brent_fmin` are bitwise equal to R `optimize()` (default `tol = .Machine$double.eps^0.25 = 2^-13`); on step functions it stops on a local plateau, as R does.
- Size branch: 50000 merged rows → `logNormCounts`, 50001 → raw counts (matching the R trace); PC standard deviations `rtol=1e-10`, |correlation| of the PCs of the first 300 cells ≥ 1-1e-10 (irlba vs ARPACK, measured about 1e-13).
- `_score_library` sends raw counts into PCA with 40000 real + 10001 artificial cells.

`tests/qc/test_scdblfinder_pipeline_oracle.py`:
- selFeatures random/cluster order is exactly the same; logNormCounts `≤1e-12` (relative), lsizes/nfeatures/nAbove2 exact, cxds `1e-9`.
- kNN features computed from R's PCA `rtol=1e-10` (including R's column-major vector recycling for `weighted`, see `docs/SCDBLFINDER.md`); |correlation| of the first 10 PCA components with irlba ≥ 0.999.
- Per round: importance, dbr.sd, xgboost parameters, first-round starting scores, corrected dbr, and the exclusion set given R scores and threshold are exactly the same; given R scores, the Python threshold is bitwise equal to R.
- Final threshold: same training mask, threshold bitwise equal to R, calls use `score >= threshold`.

Tests are skipped automatically when the fixtures are missing.
