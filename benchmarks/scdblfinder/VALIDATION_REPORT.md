# Current validation status — S5 and healthy R comparator

**Use the repaired, training-verified R baseline, not the historical xgboost3.1.2.1
results.** Stable R scDblFinder1.20.2 plus isolated xgboost1.7.8.1 passed guarded
training/CV/Booster validation. [R repair report](baseline_repair/REPORT.md).
The final English S5 report (`development-v2/final-delivery/FINAL_REPORT.md`) separates
S0 history, S1–S5 development, ablations, candidate repeats and reserved results; it and
the reserved three-seed report (`development-v2/RESERVED_EVALUATION.md`) are local
development records, not distributed with the repository.

S5 remains **experimental**, with a material hm-12k AP deficit at seeds42/17
(0.8649/0.8752 versus healthy R0.9426/0.9419). cline-ch ranking is close to R,
but native recall is only about0.22. No five-library meanAP qualification,
no universal equivalence or unseen-study claim. Default `clusters_column=None`
is random-doublet mode; optional clustered mode is still approximate. Python
scoring has no R runtime dependency.

The earlier historical report **including its correction** follows unchanged;
it is not the current valid-R comparison. The archived complete pre-final version
(`development-v2/final-delivery/history/VALIDATION_REPORT.pre-final.md`) is a local
development record, not distributed.

---

> **URGENT CORRECTION — R BASELINE TRAINING IS NOT VALIDATED.** The recorded R 4.4.3 / scDblFinder 1.20.2 / xgboost 3.1.2.1 environment deterministically reproduces a default-CV training error and silent heuristic-score fallback on a synthetic fixture: all three training calls return no Booster and scores remain identical to initialization. Historical runs did not capture per-round models/errors, so this is not a retrospective observation of every old run. All historical numbers and evidence below are preserved unchanged, but **must no longer be interpreted as evidence of superiority or inferiority versus a successfully trained R baseline**. See [baseline repair status and evidence](baseline_repair/REPORT.md). This correction supersedes conflicting historical interpretations below.

 The recorded R 4.4.3 / scDblFinder 1.20.2 / xgboost 3.1.2.1 environment deterministically reproduces a default-CV training error and silent heuristic-score fallback on a synthetic fixture: all three training calls return no Booster and scores remain identical to initialization. Historical runs did not capture per-round models/errors, so this is not a retrospective observation of every old run. All historical numbers and evidence below are preserved unchanged, but **must no longer be interpreted as evidence of superiority or inferiority versus a successfully trained R baseline**. See [baseline repair status and evidence](baseline_repair/REPORT.md). This correction supersedes conflicting historical interpretations below.

# Reproducible public benchmark: PBMC ranking gains, but a persistent species-mixture limitation

**Status: completed native-default end-to-end comparison; scTidy remains experimental.** This author-conducted comparison covers **five captured libraries from three study groups**, not five independent studies and not validation of all 16 source datasets. scTidy had higher seed-42 AP than both comparators on the four PBMC captures, but lower AP on hm-6k. On hm-6k, scTidy AP was **0.898269**, versus **0.999601** for R scDblFinder and **0.950828** for Scrublet; the disadvantage persisted at every tested seed (scTidy range **0.876494–0.921934**). This is a limitation, not evidence of universal qualification or R equivalence.

## Completed scope and audit trail

The prespecified suite comprises **39 method × library × seed records**: five libraries × three methods at primary seed 42, plus four smallest libraries × three methods × seeds 17 and 2026. All 39 had complete score and native-call coverage. The size-selected repeat libraries were PBMC A/B/C and hm-6k; pbmc-ch was not repeated. Seeds were not chosen by performance.

There were **45 total attempts: 44 successful and one setup failure**. The formal suite's ordered run IDs are matched exactly against the execution log and the `run_suite.sh` sequence, not selected by the highest AP or latest successful result. Six earlier pilot/setup attempts remain in [all_attempts.csv](results/all_attempts.csv), separate from the 39 suite rows. The first scTidy attempt failed because the isolated xgboost dependency directory was absent from the Python search path. It produced no predictions; this was not an algorithm/threshold failure. Its two baseline attempts succeeded. A complete pilot retry and the formal suite each reused the fixed settings; duplicate PBMC-A baseline prediction hashes are identical (also confirmed by the independent audit), and the successful scTidy pilot/suite hashes match. None is silently discarded or counted as a new independent capture.

Hermes independently checked all 44 successful per-cell prediction SHA256 values and ranking/classification metrics, all 39 unique prespecified combinations, complete score/call coverage, and unchanged hashes for 25 algorithm/project Python sources. The report generator rechecks prediction hashes, ID alignment, all successful metrics, the suite order, common-cell comparisons, and frozen sources. See [suite selection and audit receipt](provenance/suite-selection.json), [source hashes](provenance/source-hashes.json), [prediction checksums](results/prediction_checksums.csv), and [data checksums](results/data_checksums.csv). Raw matrices, cell IDs, truth tables, logs with local paths, and per-cell predictions are deliberately outside this repository.

## Inputs, reference labels, and cohort restrictions

| Capture | Study group / evidence | Reference assay |
|---|---|---|
| pbmc-1A-dm | Kang / GSE96583, GSM2560245, well A | Demuxlet cross-donor SNP labels |
| pbmc-1B-dm | Kang / GSE96583, GSM2560246, well B | Demuxlet cross-donor SNP labels |
| pbmc-1C-dm | Kang / GSE96583, GSM2560247, well C | Demuxlet cross-donor SNP labels |
| pbmc-ch | Stoeckius 2018, one pooled eight-donor capture | Cell hashing |
| hm-6k | Zheng/10x hgmm_6k v2.1.0, one species-mix capture | Cross-species labels |

A/B/C are separate wells from one study with overlapping donors, not independent studies. No cell-pooled headline or cell-level significance test is reported; label-assay strata remain visible. An overall equal-cell-weight pooled AP would answer a different question and is not provided. [manifest.json](manifest.json) accounts for all 16 RDS members; **11 remain excluded pending capture evidence**, not performance. HEK-HMEC barcode suffixes `-1`/`-2` suggest multiple captures and must not be merged without evidence. HMEC-orig and HMEC-rep are related (the latter a technical replicate), not independent studies.

The supplied preprocessed Xi & Li RDS counts are used without added dataset-specific QC or downsampling. Xi removed genes/droplets without reads; hm-6k maps mouse genes to human orthologs, so this is not the original dual-species feature space. Each RDS is a list: `[[1]]` is a genes × cells `dgCMatrix`, `[[2]]` a character label vector. Original cell/gene IDs are preserved. All five label vectors are unnamed and therefore align by the native matrix column order **within that same RDS**, a provenance limitation rather than independently barcode-verified truth. Named labels in the extractor must match exact cell IDs. Only exact `singlet` and `doublet` labels enter evaluation; any other label is unknown, not automatically singlet. All supplied count cells enter all detectors; truth is removed from model-input JSON.

The shared cohort is already filtered. PBMC-A's 3,298 cells exactly match 3,178 singlets + 120 doublets; GEO's additional 341 `ambs` cells are absent, not newly filtered by this runner. Parent barcode audits found A: 3,298 matches, no conflicts; B: 3,771 matches/no conflicts and 19 benchmark-only cells; C: 5,213 matches/no conflicts and 57 benchmark-only cells. B/C RDS counts (3,660/130 and 4,954/316 singlet/doublet) differ from the GEO table (3,666/128 and 4,975/308, plus 452/862 ambs). The shared labels were retained; unmatched GEO labels were not fabricated or used to relabel cells. Operational negatives are assay-relative, not proven biological singlets. Demuxlet misses same-donor doublets, hashing misses same-tag doublets, and species labels miss same-species doublets.

### Labeled population and coverage (seed 42; identical across methods)

| dataset | n_cells | n_positive | prevalence | coverage | call_coverage |
| --- | --- | --- | --- | --- | --- |
| pbmc-1A-dm | 3298 | 120 | 0.036386 | 1.000000 | 1.000000 |
| pbmc-1B-dm | 3790 | 130 | 0.034301 | 1.000000 | 1.000000 |
| pbmc-1C-dm | 5270 | 316 | 0.059962 | 1.000000 | 1.000000 |
| pbmc-ch | 15272 | 2545 | 0.166645 | 1.000000 | 1.000000 |
| hm-6k | 6806 | 171 | 0.025125 | 1.000000 | 1.000000 |

`n_positive` counts reference doublets; prevalence uses all labeled input cells. For every suite record, score and call coverage are 1.0, so finite-score pairwise common cells equal the entire labeled cohort, with zero exclusively scored cells for either method. This equality is specific to these completed runs, not an assumption for future failures.

## Actual configuration and environment

This is a **native-default end-to-end comparison**, not an equal-parameter mechanistic experiment. All score directions are high = doublet. No truth prevalence informed priors, thresholds, features, or seed selection, and no algorithm was changed after viewing scores.

- **scTidy:** frozen `sctidy-style-1.0`; `run_scdblfinder(source='X', library_column='capture', expected_doublet_rate=None, clusters_column=None, seed=seed, n_jobs=1)`. Native defaults: `n_features=1352`, `n_components=20`, `n_artificial=None` (internally max(100,2n)), `n_iterations=3`, `min_cells=30`, `overwrite=False`, `inplace=False`. One metadata capture ID per resolved library. Expected rate is the native 10x heuristic `0.008*n/1000`; it is not chemistry-specific truth. The internally derived capture RNG seed is not necessarily the input integer seed (see frozen source).
- **R scDblFinder 1.20.2:** counts-only `SingleCellExperiment`, `set.seed(seed)`, `scDblFinder(sce, clusters=NULL, BPPARAM=SerialParam())`; `knownDoublets=NULL`, `dbr=NULL`, native `dbr.per1k=.008`, `nfeatures=1352`, `dims=20`, `iter=3`, native processing/training/threshold defaults. No truth/knownDoublets supplied. Complete inspected function defaults are preserved in [r-environment.json](provenance/r-environment.json).
- **Scrublet 0.2.3:** direct `Scrublet(sparse_counts, random_state=seed)` and `scrub_doublets(verbose=False)`. Constructor defaults: expected rate **.1** (not Scanpy wrapper .06), stdev=.02, sim_doublet_ratio=2, n_neighbors=None. Native scoring defaults include min_counts=3, min_cells=3, variability percentile=85, 30 PCs, arpack, log_transform=False, mean_center=True, normalize_variance=True, approximate neighbors=True; all inspected signatures are in [environment.json](provenance/environment.json).

Thus methods differ in priors and processing; thresholds and prior mechanisms are not controlled to be equivalent. The automatic-rate heuristics can overcall relative to a species-label prevalence, which is not total biological doublet prevalence.

Observed environment: Python 3.12.11; numpy 2.2.6, scipy 1.15.2, pandas 2.3.1, anndata 0.12.0, scikit-learn 1.7.1, isolated xgboost-cpu 3.4.1, scanpy 1.11.3, Scrublet 0.2.3; R 4.4.3, scDblFinder 1.20.2, SingleCellExperiment 1.28.1, Matrix 1.7.4, BiocParallel 1.40.2, R xgboost 3.1.2.1. Linux x86_64/glibc 2.35 was recorded in run metadata. Version/default receipts were collected read-only after the suite from existing environments; **they are not a pre-run dependency lock or guarantee of bit-identical reproduction**. R xgboost emitted deprecation warnings retained in private stderr. Workers load the frozen detector explicitly; helper imports used hash-identical checkout files, not wholly vendored dependencies. Source hashes establish code identity, not complete environment isolation.

## Primary seed-42 results: ranking and native operational calls

AP is `sklearn.metrics.average_precision_score` (**not trapezoidal PR area**). AUROC and AP measure ranking, not probability calibration. Native precision/recall/F1 and call fraction are reported separately; no threshold was fitted to truth. Undefined metrics are NA rather than invented zeros.

| dataset | method | average_precision | auroc | precision | recall | f1 | call_fraction |
| --- | --- | --- | --- | --- | --- | --- | --- |
| pbmc-1A-dm | sctidy | 0.491738 | 0.829222 | 0.430108 | 0.666667 | 0.522876 | 0.056398 |
| pbmc-1A-dm | scrublet | 0.251788 | 0.737638 | 0.750000 | 0.050000 | 0.093750 | 0.002426 |
| pbmc-1A-dm | scdblfinder | 0.450428 | 0.803301 | 0.398907 | 0.608333 | 0.481848 | 0.055488 |
| pbmc-1B-dm | sctidy | 0.381025 | 0.792030 | 0.340611 | 0.600000 | 0.434540 | 0.060422 |
| pbmc-1B-dm | scrublet | 0.225999 | 0.742171 | 0.430380 | 0.261538 | 0.325359 | 0.020844 |
| pbmc-1B-dm | scdblfinder | 0.367060 | 0.762131 | 0.327586 | 0.584615 | 0.419890 | 0.061214 |
| pbmc-1C-dm | sctidy | 0.537622 | 0.843604 | 0.507212 | 0.667722 | 0.576503 | 0.078937 |
| pbmc-1C-dm | scrublet | 0.300445 | 0.757058 | 0.493671 | 0.246835 | 0.329114 | 0.029981 |
| pbmc-1C-dm | scdblfinder | 0.516339 | 0.821868 | 0.476543 | 0.610759 | 0.535368 | 0.076850 |
| pbmc-ch | sctidy | 0.640362 | 0.826784 | 0.756452 | 0.552849 | 0.638820 | 0.121792 |
| pbmc-ch | scrublet | 0.516946 | 0.778218 | 1.000000 | 0.001965 | 0.003922 | 0.000327 |
| pbmc-ch | scdblfinder | 0.627589 | 0.823729 | 0.658272 | 0.595678 | 0.625413 | 0.150799 |
| hm-6k | sctidy | 0.898269 | 0.997863 | 0.341317 | 1.000000 | 0.508929 | 0.073612 |
| hm-6k | scrublet | 0.950828 | 0.993724 | 0.932099 | 0.883041 | 0.906907 | 0.023803 |
| hm-6k | scdblfinder | 0.999601 | 0.999989 | 0.329480 | 1.000000 | 0.495652 | 0.076256 |

[Full primary table with population, coverage, resources and hashes](results/primary.csv).

![Per-library AP](figures/ap_by_library.svg)

![Five-library PR curves](figures/pr_five_libraries.svg)

### Paired AP differences on identical labeled finite-score cells

Positive differences favor scTidy. Common-cell AP is recomputed from saved predictions, not inferred by subtracting incomparable populations.

| dataset | baseline | n_common | common_prevalence | ap_difference |
| --- | --- | --- | --- | --- |
| pbmc-1A-dm | scdblfinder | 3298 | 0.036386 | 0.041310 |
| pbmc-1A-dm | scrublet | 3298 | 0.036386 | 0.239950 |
| pbmc-1B-dm | scdblfinder | 3790 | 0.034301 | 0.013965 |
| pbmc-1B-dm | scrublet | 3790 | 0.034301 | 0.155027 |
| pbmc-1C-dm | scdblfinder | 5270 | 0.059962 | 0.021283 |
| pbmc-1C-dm | scrublet | 5270 | 0.059962 | 0.237178 |
| pbmc-ch | scdblfinder | 15272 | 0.166645 | 0.012773 |
| pbmc-ch | scrublet | 15272 | 0.166645 | 0.123416 |
| hm-6k | scdblfinder | 6806 | 0.025125 | -0.101332 |
| hm-6k | scrublet | 6806 | 0.025125 | -0.052559 |

[All seed/common-cell differences and exclusive counts](results/paired_ap.csv).

**Species-mixture threshold risk:** hm-6k reference prevalence is 171/6,806 (2.5125%). At seed 42, scTidy calls 501 cells (7.3612%), precision .341317, recall 1.0, F1 .508929; R calls 519 (7.6256%), precision .329480, recall 1.0, F1 .495652; Scrublet calls 162 (2.3803%), precision .932099, recall .883041, F1 .906907. Removing every scTidy/R native positive could discard many assay-reference negatives. They are not necessarily biological false positives (same-species doublets are unobserved), but this is a concrete over-removal risk relative to the reference. Strong AUROC does not negate scTidy's AP gap or establish calibrated probabilities. Conversely, pbmc-ch Scrublet's high precision (1.0) comes with only 5 called cells and recall .001965; high precision alone is not adequate detection.

## Repeat-seed stability (not best-seed selection)

Primary seed 42 plus 17/2026 were evaluated on the four smallest captures; no seed stability is claimed for pbmc-ch. Full threshold/ranking/resource values are in [repeat_seeds.csv](results/repeat_seeds.csv) (36 rows, including primary seed for these four libraries).

| dataset | method | minimum_ap | maximum_ap |
| --- | --- | --- | --- |
| pbmc-1A-dm | sctidy | 0.483177 | 0.518349 |
| pbmc-1A-dm | scrublet | 0.247915 | 0.265879 |
| pbmc-1A-dm | scdblfinder | 0.450428 | 0.463842 |
| pbmc-1B-dm | sctidy | 0.381025 | 0.386217 |
| pbmc-1B-dm | scrublet | 0.225999 | 0.238493 |
| pbmc-1B-dm | scdblfinder | 0.352936 | 0.367060 |
| pbmc-1C-dm | sctidy | 0.530961 | 0.545541 |
| pbmc-1C-dm | scrublet | 0.295987 | 0.304081 |
| pbmc-1C-dm | scdblfinder | 0.512481 | 0.516339 |
| hm-6k | sctidy | 0.876494 | 0.921934 |
| hm-6k | scrublet | 0.950828 | 0.958386 |
| hm-6k | scdblfinder | 0.999331 | 0.999635 |

![AP across fixed seeds](figures/repeat_seed_ap.svg)

The hm-6k disadvantage remains at all three seeds; changing seeds is not a remedy or license to report the best seed. Three seeds are a limited descriptive stability check, not uncertainty intervals or a significance test.

## Resource costs and failures

All 39 suite runs finished within 1,800 seconds and 16 GiB observed RSS. Runs were serial, with OMP/OpenBLAS/MKL/NUMBA/VECLIB thread environment values set to 1 and explicit method thread controls where exposed. Wall time includes worker interpreter/package startup, data loading, scoring and writing predictions, but not the parent's RDS extraction/matrix transposition. psutil sampled process plus descendants approximately every .2 seconds; summing RSS can double-count shared pages and miss short peaks. These are observed process estimates, not precise unique resident memory or OS-enforced maxima. Cache/warm-start, package startup, run order and hardware affect timings; no randomized timing trial was performed. Full CPU model/core/RAM metadata was not captured at run time, limiting cross-machine resource interpretation.

| dataset | method | wall_seconds | peak_rss_gib |
| --- | --- | --- | --- |
| pbmc-1A-dm | sctidy | 39.270366 | 0.581036 |
| pbmc-1A-dm | scrublet | 4.045800 | 0.445961 |
| pbmc-1A-dm | scdblfinder | 18.966225 | 1.205925 |
| pbmc-1B-dm | sctidy | 51.828948 | 0.591904 |
| pbmc-1B-dm | scrublet | 4.688317 | 0.468613 |
| pbmc-1B-dm | scdblfinder | 20.464752 | 1.242508 |
| pbmc-1C-dm | sctidy | 91.922365 | 0.713398 |
| pbmc-1C-dm | scrublet | 6.392748 | 0.578457 |
| pbmc-1C-dm | scdblfinder | 22.794667 | 1.450356 |
| pbmc-ch | sctidy | 749.693725 | 1.486683 |
| pbmc-ch | scrublet | 14.262617 | 0.874870 |
| pbmc-ch | scdblfinder | 42.178425 | 1.923161 |
| hm-6k | sctidy | 161.938134 | 4.853226 |
| hm-6k | scrublet | 14.033828 | 2.206966 |
| hm-6k | scdblfinder | 49.205612 | 2.985111 |

![End-to-end resource costs](figures/resources.svg)

All 45 attempts, including the setup failure, have [status records](results/all_attempts.csv). The original workers do **not** independently checkpoint scores before native threshold selection; therefore amendment 002's requested score-success/threshold-success separation was not implemented as a general recovery mechanism. No threshold failure occurred in this suite, all score/call coverage is complete, and existing metrics are unaffected. The generator's observed score/threshold flags describe saved outputs only. The full-coverage pilot was likewise unaffected. Do not claim that future automatic-threshold failures would preserve scores with these workers.

## Protocol history and limits of the conclusion

[Archived protocol copy](PROTOCOL.original.md), [current protocol](PROTOCOL.md), [amendment 001](PROTOCOL.amendment-001.json), and [amendment 002](PROTOCOL.amendment-002.md) retain the history rather than resetting the freeze. **Archival discrepancy:** the initial v1 hash `00011e54c4780ae984f41ee4d963da23458d27fe7961f5f7dd3031dbe9a2ec63` is preserved in the original receipt/hash record, but the file now named `PROTOCOL.original.md` is the amendment-001 version, recorded as `13a1019345359bf19e9df8977d1ff459b4f5331f9049646af1622789167830ad`. It must not be represented as recovered initial-v1 bytes. On 2026-12-09 the project name was changed from ScTidy to scTidy in the three Markdown protocol files (no other change); the old and new hashes are in the [rename receipt](provenance/rename-2026-12-09-receipt.json). Current per-file hashes and this limitation are in [protocol-hashes.json](provenance/protocol-hashes.json), with the [original amendment-001 receipt](provenance/amendment-001-original-receipt.json). The independent amendment-002 receipt records no runs.jsonl at recording time but explicitly does not certify that no worker had started; no blanket claim is made that every clarification preceded all real scoring. The direct Scrublet .1 correction was documented as pre-score; method-source hashes stayed unchanged. Amendment 002's common-cell metrics, related-study grouping, reference-label distinctions and native-default framing are applied here, while the score/threshold-worker limitation above remains explicit.

The results support a bounded statement: **this version showed higher AP on four PBMC captures, but a repeatable AP limitation on the species mixture and method-specific threshold trade-offs.** They do not demonstrate universal qualification, R equivalence, unseen external validation, homotypic accuracy, chemistry generalization, calibrated probabilities, or correctness of the rest of scTidy. These historical data were used by the original R method's authors, including development work; comparisons are transparent reproductions on shared benchmark representations, not a fresh unseen holdout. Three heterogeneous study groups, imperfect/pre-filtered reference labels, and 11 unresolved members limit scope. No formal cell-level significance test or universal pass margin is asserted. scTidy remains experimental.

## Attribution, acquisition, and reproduction

Data: Nan Miles Xi and Jingyi Jessica Li, *Benchmarking computational doublet-detection methods for single-cell RNA sequencing data*, [Zenodo DOI 10.5281/zenodo.4562782](https://doi.org/10.5281/zenodo.4562782), **[CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/)**. Derived changes here are sparse MTX export, preserved source axes, exact label whitelist, and score/metric/figure computation; not new raw data or reannotation. The software licenses are separate from the dataset license. Cite the source studies as well:

- Xi NM, Li JJ. Cell Systems 12, 176–194.e6 (2021). [10.1016/j.cels.2020.11.008](https://doi.org/10.1016/j.cels.2020.11.008).
- Kang HM et al. Nature Biotechnology 36, 89–94 (2018). [10.1038/nbt.4042](https://doi.org/10.1038/nbt.4042).
- Stoeckius M et al. Genome Biology 19, 224 (2018). [10.1186/s13059-018-1603-1](https://doi.org/10.1186/s13059-018-1603-1).
- Zheng GXY et al. Nature Communications 8, 14049 (2017). [10.1038/ncomms14049](https://doi.org/10.1038/ncomms14049).
- Germain PL et al. *Doublet identification in single-cell sequencing data using scDblFinder*. F1000Research 10, 979. [10.12688/f1000research.73600.2](https://doi.org/10.12688/f1000research.73600.2).
- Wolock SL, Lopez R, Klein AM. *Scrublet: Computational Identification of Cell Doublets in Single-Cell Transcriptomic Data*. Cell Systems 8, 281–291.e9 (2019). [10.1016/j.cels.2018.11.005](https://doi.org/10.1016/j.cels.2018.11.005).

Download the fixed archive (749,858,998 bytes; published MD5 `72d393ecc0fecf5bb91571ccd985f233`), retain attribution, and verify checksums:

```sh
curl -L 'https://zenodo.org/api/records/4562782/files/real_datasets.zip/content' -o real_datasets.zip
printf '72d393ecc0fecf5bb91571ccd985f233  real_datasets.zip\n' | md5sum -c -
unzip real_datasets.zip -d raw-rds
# Set local paths, using the existing environments; do not upgrade them.
export BENCH_PROJECT=/path/to/scTidy
export BENCH_DATA=/path/to/private/extracted
export BENCH_RESULTS=/path/to/private/results
export BENCH_SNAPSHOT=/path/to/frozen/benchmark-snapshot
export BENCH_PYTHON=/path/to/existing/python
export BENCH_RSCRIPT=/path/to/existing/Rscript
export BENCH_PYTHONPATH=/path/to/isolated/dependencies
# Locate each archive member under raw-rds, then export all five resolved captures:
for d in pbmc-1A-dm pbmc-1B-dm pbmc-1C-dm pbmc-ch hm-6k; do
  "$BENCH_RSCRIPT" "$BENCH_PROJECT/benchmarks/scdblfinder/extract_rds.R" \
    "raw-rds/$d.rds" "$BENCH_DATA/$d" "$d"
done
# Requires a source snapshot matching provenance/source-hashes.json.
bash "$BENCH_PROJECT/benchmarks/scdblfinder/run_suite.sh" > suite.log 2>&1
# Generation only: reads saved predictions; never invokes model workers.
"$BENCH_PYTHON" "$BENCH_PROJECT/benchmarks/scdblfinder/summarize.py" \
  --results "$BENCH_RESULTS" --suite-log suite.log \
  --audit independent-audit.json --snapshot "$BENCH_SNAPSHOT" \
  --data "$BENCH_DATA" --output "$BENCH_PROJECT/benchmarks/scdblfinder"
```

`--audit` expects the independent audit JSON produced for those saved attempts, not a supplied claim that new run IDs match the old audit. For regenerating these exact artifacts use the archived original suite log/audit and private results; fresh runs require a fresh independent audit. Environment receipts are evidence of observed versions, not a portable conda/pip lock. Publishing only this compact report, tables, figures, provenance IDs/checksums and code does not publish raw data or per-cell predictions; those can be regenerated from the attributed public source. See [README](README.md) for the harness entry points.
