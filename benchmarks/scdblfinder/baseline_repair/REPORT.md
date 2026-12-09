# Repaired scDblFinder R Baseline

## Validity

The historical R result set remains intact and its version label remains a historical fact, not evidence of successful training. Under isolated R xgboost 1.7.8.1 (official CRAN archive; SHA-256 `394d6fd00b2fe97549c7a7e6598df86448cdfbd7c0af45b0c17f7b9e81bc1be9`; Apache-2.0), the unmodified scDblFinder 1.20.2 default CV path now completes on a deterministic synthetic fixture. Traces record each actual `xgb.cv` result and each of three actual `xgb.Booster` returns; each model is serialized and hashed. Three-round scores differ from initialization. An injected training failure yields no models and the guard rejects the result. No rounds were fixed and no CV was skipped; no R algorithm code was patched.

The guarded worker retains counts-only `SingleCellExperiment`, exact IDs/order, `set.seed`, `clusters=NULL`, `SerialParam`, and all native defaults. Truth exists only in evaluator-private files. Runs use one thread and per-run 1800-second/16-GiB process-tree limits.

## Seed 42

| library | historical R AP (unverified training) | repaired R AP | Scrublet AP | scTidy AP | repaired R AUROC | precision | recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| pbmc-1A-dm | 0.450428 | 0.512065 | 0.251788 | 0.491738 | 0.826931 | 0.409326 | 0.658333 |
| pbmc-1B-dm | 0.367060 | 0.399313 | 0.225999 | 0.381025 | 0.772104 | 0.334694 | 0.630769 |
| pbmc-1C-dm | 0.516339 | 0.563534 | 0.300445 | 0.537622 | 0.842109 | 0.502392 | 0.664557 |
| pbmc-ch | 0.627589 | 0.635985 | 0.516946 | 0.640362 | 0.823957 | 0.751576 | 0.562279 |
| hm-6k | 0.999601 | 0.897199 | 0.950828 | 0.898269 | 0.998124 | 0.386005 | 1.000000 |

Historical values are reproduced for comparison without modification. The repaired scores differ from the old values, but this comparison alone does not identify how much difference is attributable to prior fallback versus run-to-run or environment variation. AP/AUROC describe ranking; precision/recall reflect native thresholds. Results are descriptive across five captures, not independent-study generalization or universal qualification.

## Repeat seeds

| library | seed 17 AP | seed 42 AP | seed 2026 AP | minimum | maximum |
|---|---:|---:|---:|---:|---:|
| pbmc-1A-dm | 0.554435 | 0.512065 | 0.533186 | 0.512065 | 0.554435 |
| pbmc-1B-dm | 0.377312 | 0.399313 | 0.393993 | 0.377312 | 0.399313 |
| pbmc-1C-dm | 0.579313 | 0.563534 | 0.573123 | 0.563534 | 0.579313 |
| hm-6k | 0.932477 | 0.897199 | 0.961278 | 0.897199 | 0.961278 |

## Reproduction and audit

All 13 prespecified combinations (five seed-42 libraries and four smaller libraries at seeds 17 and 2026) completed. No hm12k or clinech holdout was run. Independent metric recomputation matched each stored record within `1e-12`; ID order, complete coverage, and all three model/CV traces were verified. Detailed paths, metrics and hashes are in `independent-metrics.csv`, `results/runs.jsonl`, and per-run `training-trace.json` plus serialized models. Synthetic health evidence is under `health/`; environment and source/library checksums are recorded alongside results.

This does not establish retrospective success/failure for any individual historical run. Keep the historical report and numbers, but interpret them only as legacy recorded scores with training unverified.

