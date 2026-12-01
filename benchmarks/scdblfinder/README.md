> **URGENT CORRECTION — R BASELINE TRAINING IS NOT VALIDATED.** The recorded R 4.4.3 / scDblFinder 1.20.2 / xgboost 3.1.2.1 environment deterministically reproduces a default-CV training error and silent heuristic-score fallback on a synthetic fixture: all three training calls return no Booster and scores remain identical to initialization. Historical runs did not capture per-round models/errors, so this is not a retrospective observation of every old run. All historical numbers and evidence below are preserved unchanged, but **must no longer be interpreted as evidence of superiority or inferiority versus a successfully trained R baseline**. See [baseline repair status and evidence](baseline_repair/REPORT.md). This correction supersedes conflicting historical interpretations below.

> **URGENT CORRECTION — R BASELINE TRAINING IS NOT VALIDATED.** The recorded R 4.4.3 / scDblFinder 1.20.2 / xgboost 3.1.2.1 environment deterministically reproduces a default-CV training error and silent heuristic-score fallback on a synthetic fixture: all three training calls return no Booster and scores remain identical to initialization. Historical runs did not capture per-round models/errors, so this is not a retrospective observation of every old run. All historical numbers and evidence are preserved unchanged, but **must no longer be interpreted as evidence of superiority or inferiority versus a successfully trained R baseline**. See [baseline repair status and evidence](baseline_repair/REPORT.md). This correction supersedes conflicting historical interpretations below.

# ScDblFinder-style benchmark: public-data comparison (experimental)

The completed [VALIDATION_REPORT.md](VALIDATION_REPORT.md) contains the historical five-capture native-default comparison (R training validity is unverified; see the correction above), tables, figures, failure history, provenance, and limitations. All 39 prespecified suite records had complete score/call coverage; 45 total attempts include pilots and one setup-path failure. Against that historical (unverified-training) R baseline, ScTidy's seed-42 AP exceeded both baselines on four PBMC captures but was lower on hm-6k. Against the repaired R baseline ([baseline_repair/REPORT.md](baseline_repair/REPORT.md), seed 42) the picture changes: R AP is higher than ScTidy on PBMC A/B/C (0.512/0.399/0.564 vs 0.492/0.381/0.538), ScTidy is marginally higher on pbmc-ch (0.640 vs 0.636), and the two are close on hm-6k (0.898 vs 0.897). This is not universal qualification or R parity. These historical Xi & Li data were used in scDblFinder work and are **not an unseen external validation set**.

To regenerate compact public artifacts without running methods, use `summarize.py --results PRIVATE_RESULTS --suite-log SUITE_LOG --audit INDEPENDENT_AUDIT_JSON --snapshot FROZEN_SNAPSHOT --data EXTRACTED_DATA --output benchmarks/scdblfinder`. It verifies suite log order, per-cell hashes, metrics and sources. See the report for full acquisition, extraction and execution commands. [ARTIFACTS.sha256](ARTIFACTS.sha256) covers the generated artifacts (as of 2026-11-21 `sha256sum -c` fails for `VALIDATION_REPORT.md` and `summarize.py`, which were edited after the hashes were recorded; the hashes were not regenerated); large data and per-cell results remain outside source control.

## Data and provenance

Xi and Li, *Benchmarking Computational Doublet-Detection Methods for Single-Cell RNA Sequencing Data*, Zenodo [10.5281/zenodo.4562782](https://doi.org/10.5281/zenodo.4562782), CC-BY-4.0. Attribute the authors, original article, DOI, license link, and processing changes. Raw counts and predictions are not committed. The complete inventory is retained in `manifest.json`. It now marks seven of the 16 members resolved: the five suite captures plus `cline-ch` and `hm-12k`, which were resolved after the historical suite and are not part of it. Eight are pending capture evidence and `HEK-HMEC-MULTI` is excluded unresolved. The "11 remain excluded" statement in VALIDATION_REPORT.md reflects the suite-time state. The PBMC A/B/C wells are distinct captures within one study, not independent studies. `HMEC-rep-MULTI` is a technical replicate of `HMEC-orig-MULTI`; related-study summaries must group them. `hm-6k` uses Xi's ortholog-mapped mouse-to-human representation, not raw dual-species features.

PBMC A/B/C shared RDS labels are not rewritten to match GEO. PBMC-A contains 3,178 singlets and 120 doublets (3,298 cells), equal to 3,298=3,178+120, while GEO has additional `ambs` (341 for A) excluded from the shared RDS cohort. B/C contain source-count discrepancies versus GEO; preserve the RDS labels and report the discrepancy rather than fabricate concordance. Negative annotations are assay-relative reference negatives, not biological proof of singlets. Demuxlet, hashing, and species-mixture labeling have different blind spots.

## Prespecified execution

The protocol and amendment history are in `PROTOCOL.md`, `PROTOCOL.original.md`, and the corresponding hash files. Primary seed is 42. Direct Scrublet 0.2.3 constructor native expected rate is 0.1 (not Scanpy wrapper 0.06); scDblFinder 1.20.2 runs with `clusters=NULL`; ScTidy expected rate is `None`. Do not tune from labels or pilot outcomes. Each method is isolated, serial, bounded at 1,800 seconds and 16 GiB observed descendant RSS. The runner verifies frozen source hashes, removes truth from model input, stores append-only run records, rejects stale/incorrect prediction axes, and keeps private per-cell artifacts outside the repository.

## Extraction and commands

The R extractor reads only the verified schema: list element `[[1]]` is a genes-by-cells `dgCMatrix`, `[[2]]` labels. It preserves source IDs and cell order; unnamed labels are aligned by same-object matrix column order with that limitation recorded; named labels must match exact IDs. Only exact `singlet` and `doublet` labels enter binary metrics; all other labels become unknown. Counts for every cell remain in detector input.

Use existing environments without upgrading. Set explicit paths (the dependency path is optional):

```sh
export BENCH_PROJECT=/path/to/ScTidy
export BENCH_DATA=/path/to/private/extracted
export BENCH_RESULTS=/path/to/private/results
export BENCH_SNAPSHOT=/path/to/frozen/benchmark-snapshot
export BENCH_PYTHON=/path/to/existing/squidpy_an/bin/python
export BENCH_RSCRIPT=/path/to/existing/env1119/bin/Rscript
export BENCH_PYTHONPATH=/path/to/isolated/dependencies
bash "$BENCH_PROJECT/benchmarks/scdblfinder/run_suite.sh"
```

The suite runs five resolved captures at seed 42, then repeats seeds 17 and 2026 on the four smallest captures selected by cell count before scoring (PBMC A/B/C and hm-6k). Run synchronously in a tracked terminal/session; do not detach it. Each dataset-method attempt has a unique immutable directory. Tests: `python -m pytest tests/benchmark_scdb`. Synthetic tests are harness checks, not model evidence.
