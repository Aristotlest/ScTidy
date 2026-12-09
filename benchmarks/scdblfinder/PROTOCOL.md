# Independent public-data validation protocol, v1

Status: frozen before any real-data model scores. No outcome is predeclared a pass.

## Scope
Validate the currently implemented scTidy scDblFinder-style Python detector, not full R equivalence and not the whole scTidy package. No private research data. No automatic GitHub publication. Snapshot relevant source files and record SHA256; benchmark must load the frozen snapshot, not files that may change during development. Changing algorithm after inspecting labels/scores creates a new development version, and these data cease to be untouched validation.

## Data
Xi & Li benchmark, Zenodo record 4562782, DOI 10.5281/zenodo.4562782, real_datasets.zip, CC-BY-4.0, expected bytes 749858998 and MD5 72d393ecc0fecf5bb91571ccd985f233. Download recipe and attribution published, raw counts not committed. All 16 provided datasets are included in the manifest and accounted for; no outcome-based exclusion. Confirm independent capture identities and label taxonomy from the paper before primary interpretation. Exclude ambiguous/negative/unknown labels from evaluation only, retain valid count cells for detection; report all exclusions. A negative experimental label is an operational benchmark negative, not biological proof of singlet status. Related/derived datasets must be grouped by experiment; do not count them as independent replicates.

## Baselines and inputs
Frozen scTidy Python implementation; R scDblFinder 1.20.2 currently installed (fixed stable release, not the 1.27 development reference used for source inspection); Scrublet 0.2.3 currently installed. Optional extra ports are not mandatory and cannot displace these baselines. Same provided count matrix and full cell set for each method. No added dataset-specific QC, no downsampling presented as full-data result. Preserve provided feature/cell IDs or disclose generated positional IDs if absent. Independent capture libraries must be scored separately; do not merge or fabricate libraries. Reject unresolved mixed-capture input from primary result and record why.

## Prespecified settings
Seed 42 primary for all resolved datasets. Repeat seeds 17 and 2026 for up to four smallest independent resolved libraries (size-only selection before scores) to test variability. Use original method defaults, single thread where exposed, recorded versions. scTidy expected_doublet_rate=None (10x heuristic) and optional no-cluster mode; R automatic rate/default clustering settings and exact arguments recorded; direct Scrublet 0.2.3 constructor native default expected_doublet_rate=.1 (not Scanpy wrapper .06); scDblFinder 1.20.2 native clusters=NULL, not harmonized calibration. Never derive expected rates from observed truth. No label-guided tuning, threshold selection, or best-seed selection. A secondary harmonized-prior experiment can be added only as separately labeled sensitivity, not replace native-default primary results.

## Evaluation
Primary ranking metric: sklearn average_precision_score (AP); do not call trapezoidal PR area the same metric. Report AUROC and annotated-positive prevalence per dataset. Native-threshold operational precision/recall/F1, call fraction, unassessed fraction and evaluated cell count. Undefined precision/recall explicitly NA with reasons, not fake 0. AP/AUROC undefined for one-class labels. Scores missing are not 0 or singlet; report coverage and evaluate complete scored labeled cases; if coverage differs, give common-cell sensitivity and do not compare silently different populations. Compare ranking separately from threshold calibration. No overall accuracy headline and no score correlation as accuracy proxy.

Per-method isolated subprocess: wall time, peak RSS including descendants where measurable, timeout/failure/threshold failure status and stderr retained. Record hardware, platform, input checksums, package versions, exact commands. Single-thread defaults; memory figures are observed process estimates, not guaranteed maxima. Bound each method/library/seed to 1800s and 16GiB observed RSS; watchdog records censored timeout/OOM-style stop, never synthesizes scores. Warm-start/cache effects disclosed.

Summarize per-library paired AP differences versus each baseline; equally weighted independent-experiment summaries, never pooled cells across datasets. Include worst cases and failures, no selected-success-only figures. Show PR curves per dataset, AP table/plot, runtime/memory and repeat-seed variation. No formal cell-level significance test or universal quality threshold. Any descriptive margin (e.g. AP drop >.05) is a warning to investigate, not a prevalidated noninferiority criterion. Small heterogeneous public panel cannot establish universal qualification, homotypic accuracy, or chemistry generalization.

## Public claim rules
If successful: 'Evaluated on [N] public labeled libraries; [actual metrics], with documented limitations.' Never 'validated to match scDblFinder', 'universally qualified', or 'independent external validation' (authors conduct this benchmark). If results are poor or incomplete, publish limitations and keep experimental status. Failures in the rest of scTidy are outside scope and remain disclosed separately.

## Tests and deliverables
Synthetic parser/alignment/metric/failure handling tests, tiny true model smoke tests, independent checks of per-cell outputs and metric recomputation. English GitHub-facing protocol, source/data manifest, scripts, commands, environment snapshots, compact metrics/plots, per-cell prediction artifacts outside git with checksums. No credentials, absolute personal paths in public docs, private data or fabricated outputs. Public text separates work completed from planned. Do not run tests claiming AP validation on artificial labels as real-data evidence.


## Amendment 001 (pre-score clarification)
The direct `scrublet.Scrublet` constructor in installed Scrublet 0.2.3 has native expected_doublet_rate=0.1; 0.06 is a Scanpy-wrapper default and is not used. scDblFinder 1.20.2 uses `clusters=NULL` (random mode) unless explicitly configured. This correction was recorded before real scores; the original protocol hash is retained in `PROTOCOL.original.sha256`.

## Dataset identity and label caveats
This historical Xi & Li panel was also used in prior scDblFinder work; it is not an unseen external validation set. HMEC-rep-MULTI is a technical replicate of HMEC-orig-MULTI; group summaries must respect study grouping. The hm-6k shared counts use mouse-to-human ortholog mapping and are not the original dual-species feature space. For PBMC A/B/C the shared RDS has 3,298 / 3,790 / 5,270 cells and its included binary labels exclude GEO `ambs`; A's 3,298 equals 3,178 singlets + 120 doublets, while B/C RDS/GEO label discrepancies remain as sourced and are not repaired or relabeled. Report the RDS cohort as prefiltered/discordant relative to GEO. Negative calls are assay-relative.
