# scDblFinder 1.28.0 vs scTidy: full-pipeline comparison (synthetic)

Native R `scDblFinder()` 1.28.0 (R 4.6.2, xgboost 3.4.2.1) and scTidy
`run_scdblfinder()` (`scDblFinder-1.28.0-port`, xgboost 3.4.1, scikit-learn
1.7.1) on the same synthetic counts. Both sides use the planted doublet rate as
`dbr` / `expected_doublet_rate` and package defaults otherwise (1352 features,
20 dims, 3 iterations, default artificial count). Seeds 1-5 on each side;
random mode (`clusters=NULL`) and explicit clusters (true type; a doublet
carries its first parent's type).

| scenario | cells | types | planted heterotypic doublets | genes |
|---|---|---|---|---|
| S1 | 2000 | 5 | 8% (160) | 2000 |
| S2 | 1500 | 3 | 5% (75) | 1500 |
| S3 | 3000 | 8 | 10% (300) | 2000 |

Counts are negative binomial (size 5) from per-type profiles (5% marker genes
up 3-12x), log-normal library sizes (median ~2500 UMI); doublets draw from the
summed means of two different types (`simulate.R`).

## Acceptance criteria (fixed before the runs)

R's own seed-to-seed spread is the reference; the port is not expected to be
bitwise identical (separate RNG streams, irlba vs ARPACK PCA, xgboost builds).

- A1: median Spearman(Py, R) >= min Spearman(R, R) - 0.05
- A2: median Cohen's kappa(Py, R) >= min kappa(R, R) - 0.10
- A3: mean AUROC(Py) >= mean AUROC(R) - 0.02
- A4: no R run warns "A training iteration failed"; every Python run assessed

## Result

| scenario | mode | cells / doublets | Spearman R-R min / Py-R median | kappa R-R min / Py-R median | AUROC R / Py | AP R / Py | called R / Py (mean) | A1 A2 A3 A4 |
|---|---|---|---|---|---|---|---|---|
| S1 | random | 2000 / 160 | 0.572 / 0.618 | 0.907 / 0.920 | 0.9996 / 0.9996 | 0.992 / 0.994 | 189 / 193 | pass pass pass pass |
| S1 | cluster | 2000 / 160 | 0.374 / 0.521 | 0.997 / 0.997 | 1.0000 / 1.0000 | 1.000 / 1.000 | 160 / 160 | pass pass pass pass |
| S2 | random | 1500 / 75 | 0.770 / 0.815 | 0.829 / 0.847 | 0.9971 / 0.9973 | 0.944 / 0.926 | 154 / 153 | pass pass pass pass |
| S2 | cluster | 1500 / 75 | 0.261 / 0.480 | 0.993 / 0.993 | 0.9986 / 1.0000 | 0.997 / 0.999 | 74 / 68 | pass pass pass pass |
| S3 | random | 3000 / 300 | 0.595 / 0.666 | 0.927 / 0.948 | 0.9995 / 0.9995 | 0.996 / 0.996 | 316 / 304 | pass pass pass pass |
| S3 | cluster | 3000 / 300 | 0.385 / 0.472 | 0.993 / 0.996 | 1.0000 / 1.0000 | 1.000 / 1.000 | 297 / 297 | pass pass pass pass |

All criteria pass: True

Median R-R Spearman / kappa: S1 0.643 / 0.926 (random), 0.471 / 1.000
(cluster); S2 0.802 / 0.844, 0.464 / 1.000; S3 0.655 / 0.946, 0.516 / 0.998.
Spearman is taken over all cells, so it is dominated by the order of
low-scoring singlets, which varies between R seeds as well; doublet calls
(kappa) are the stable quantity. No R warning was raised in any run. Mean
runtime per run: R 8.6-13.2 s, Python 4.6-8.1 s (single thread).

Scope: these scenarios separate doublets almost perfectly (AUROC >= 0.997 on
both sides), so A3 has little power here; the comparison establishes
run-to-run agreement with R on clean heterotypic doublets, not accuracy on
hard real data. Per-cell outputs stay outside the repository.

## Run

```bash
bash benchmarks/scdblfinder/r128-comparison/run_all.sh WORK_DIR 12
```

`run_all.sh` simulates the data, runs 60 single-threaded jobs (12 parallel),
and writes `comparison.json` / `comparison.md` here. Override the interpreters
with `RSCRIPT=` / `PYTHON=`.
