# Donor-heldout reference mapping and empirical rejection calibration

`reference_mapping_validation` exports three read-only function APIs:
`evaluate_reference_mapping`, `apply_reference_mapping_rule`, and
`summarize_reference_mapping`. It reuses `sc_label_prediction` frozen-reference
PCA and kNN, without a second predictor, batch alignment, external resources,
normalization, file writes or object metadata writes. Existing APIs/defaults are
unchanged. All multi-table outputs are one assignable dict; no fitted models,
full expression copies or embeddings are retained in evaluation results.

## Explicit partition API

```python
from sctidy.annotation.reference_mapping_validation import evaluate_reference_mapping

result = evaluate_reference_mapping(
    data, donor_column='donor', label_column='cell_type',
    genes=['gene0', 'gene1'], source='layer:log',
    expression_scale='log_normalized', n_components=1, k=3, random_seed=0,
    max_dense_bytes=268435456,
    train_donors=['train0', 'train1'],
    calibration_donors=['cal0', 'cal1'],
    evaluation_donors=['test0', 'test1'],
    thresholds=[{'min_support': .7, 'max_distance': None},
                {'min_support': .8, 'max_distance': 2.}],
    max_empirical_error=.1, withheld_label=None,
)
```

AnnData or sctidy_object input is accepted. Donor and label columns must be distinct,
complete, uniquely named, and contain hashable scalar values. Donor values may be
integer zero; they are not stringified. All three nonempty donor lists must be
unique, pairwise disjoint and together cover the observed donors exactly (no
implicit ignored donors). Duplicate/missing/blank cell or feature IDs, duplicate
metadata columns, missing donor/truth labels, absent genes, insufficient training
classes, requested PCA rank/dimensions, oversized k and incompatible sources fail
with an early error. No silent gene intersection, k/rank clipping or donor re-split
is allowed. Backed inputs are unsupported. Expression scale is an explicit caller
assertion, not inferred from numbers; comparable nonnegative log-normalized units
are required. Selected raw axes are respected. See [REFERENCE_MAPPING.md](REFERENCE_MAPPING.md)
for the reused numerical-rank, source, voting and reference-row tie contracts.

This API implements an **explicit fixed partition**, not automatic leave-one-donor
cross-validation over the entire dataset. Each evaluation donor is a held-out fold
against the same training-only model. Training donors fit PCA and the neighbors;
calibration donors only select a rejection rule; assessment donors never fit PCA,
neighbors, or thresholds. Reusing a frozen basis across these evaluation donors
is intentional. Training/calibration/evaluation donor roles are returned in
`params`. No calibration cells are added to the final fitted reference. To assess
other training sets, make explicit separate calls with valid disjoint partitions;
do not tune a rule or choose a feature list after observing assessment results.
Donor separation alone cannot prevent leakage from upstream preprocessing or
user-selected hyperparameters; those decisions must also be training-only or
externally fixed.

## Unknown truth policy

`withheld_label=None` means all truths are known labels for scoring; labels absent
from training are flagged `unseen_in_training` and remain known classification
errors, not silently called low support or unknown. No unknown metric has a
denominator when there are no declared unknown cells.

An explicit scalar `withheld_label` implements leave-one-type-out assessment:
all cells of that type are excluded from training (PCA **and** neighbors), while
calibration/evaluation cells with exactly that truth label have `is_unknown=True`.
The label must originally occur in training donors and must occur in both
calibration and evaluation partitions. At least two observed classes must remain
in training. Other unseen truths stay separate. This is a synthetic missing-type
stress test, not an exhaustive open-set detection benchmark. Neither candidates
nor truth labels are rewritten to a fake 'unknown' category. Candidate label and
truth retain input categorical levels/order, including unused levels and zero.
`truth_status` is `known`, `unseen_in_training`, or `declared_unknown`; `reason`
separately describes acceptance/rejection.

## Empirical objective and deterministic choice

Each caller-ordered threshold dict must contain exactly `min_support` (None or
finite [0,1]) and `max_distance` (None or finite nonnegative). No thresholds are
invented. For each family member, ties reject first; then support below the cutoff
rejects; then nearest distance above the cutoff rejects. Threshold equality is
accepted. The candidate, support, margin and distance always survive rejection.
Raw support is a vote fraction, **not a calibrated probability**.

The explicit objective is maximum **unweighted macro-calibration-donor coverage**
subject to **pooled accepted-cell empirical error <= max_empirical_error**, with
at least one accepted calibration cell. Accepted unknowns count as errors, as do
wrong known candidates. Ties choose lower empirical error and then the earliest
caller threshold. The pooled empirical bound is a descriptive calibration-set
constraint, not a confidence interval, donor-level inferential bound or
finite-sample/distribution-free guarantee. Family search can overfit calibration
donors; evaluation donors remain distinct precisely to assess that rule honestly.
`threshold_family` returns every candidate, counts, denominators, feasibility and
objective score, including infeasible members. No p-values are computed.

If no family member qualifies, `rule.status='infeasible'`, parameters and selected
ID are None, fold statuses are `calibration_infeasible`, assessment `accepted`
and `predicted_label` are NA, and `reason='calibration_unavailable'`. Raw scores
and candidates remain available; metric tables are empty, not fabricated zeros.
`calibration_predictions` in this case are raw unthresholded mapping outputs and
must not be interpreted as an applied calibrated rule. Applying an unavailable
rule raises ValueError rather than accepting cells under an invented threshold.
Numeric/input/rank failures raise early errors rather than partially completed
fold tables. Successful folds report `ok` and explicit row counts.

## Separate rule application

```python
from sctidy.annotation.reference_mapping_validation import apply_reference_mapping_rule
from sctidy.annotation.label_prediction import map_query_labels

# Check availability before application; infeasible rules must not be applied.
if result['rule']['status'] == 'ok':
    filtered = apply_reference_mapping_rule(raw_predictions, rule=result['rule'])
    # Equivalent rejection parameters for an already fitted compatible model:
    mapped = map_query_labels(
        query, reference_model=model, source='layer:log',
        expression_scale='log_normalized', k=3,
        **result['rule']['parameters'],
    )
```

These are trusted in-memory rules/tables, not authenticated or serialized model
artifacts. The caller must retain the same fitted reference, genes, source scale,
rank and k when reusing rules. The function preserves row order and dtype and does
not merge metadata. Input metadata named like output columns cannot overwrite
predictions. Duplicate metadata columns are rejected before any computation.

## Outputs and denominators

- `predictions`: original input order restricted to evaluation donors, indexed by
  original cell IDs, with existing `candidate_label`, `predicted_label`, `accepted`,
  `support`, `margin`, `nearest_distance`, `reason`, plus `fold`, `donor`, `truth`,
  `is_unknown`, `unseen_in_training`, `truth_status`. It is genuinely out-of-fit and
  out-of-calibration, not resubstitution predictions.
- `calibration_predictions`: distinct calibration cells; no duplicate evaluation
  matrix. Threshold choice uses only these cells.
- `per_donor` and `per_class`: observed groups only. `coverage=n_accepted/n_cells`;
  `selective_accuracy=n_correct_accepted/n_accepted`;
  `empirical_error=n_errors_accepted/n_accepted`; `known_coverage` divides accepted
  known cells by all known cells; unknown false acceptance/rejection divide by all
  declared unknown cells. All numerators/denominators are explicit columns. Zero
  denominator ratios are NaN, not zero. Unknown candidates can never count correct.
- `confusion`: sparse observed donor × original truth × original candidate ×
  accepted counts. Accepted is a separate axis; rejection is not a made-up label.
  Counts include rejections and sum to the assessment cell count.
- `macro_donor`: unweighted donor means, each with `n_donors_defined` and
  `n_donors_total`. Undefined donor ratios are excluded explicitly. Per-class
  summaries are descriptive pooled-cell counts, not independent biological repeats.
- `shifts`: per-evaluation-donor mean support/distance, pooled calibration baseline,
  differences and both sample sizes. These are descriptive score shifts in the
  same frozen PCA, **not batch correction** or evidence of causation.
- `rule`, `threshold_family`, `folds`, `params`: chosen empirical parameters, complete
  search family, fold status, and explicit analysis settings/partition/truth policy.

The existing conservative fit/map array guards run before densification. This
wrapper preflights them before creating views; views avoid an additional dense
full-reference copy. One model and one donor map are active at a time, with no
full-data embedding or query×reference distance matrix retained. Guards are not
RSS limits; metadata, sparse structures and concatenated output tables add memory.
Runtime is still exact-neighbor CPU work; this is not a large-atlas performance
claim. Nothing mutates input/global RNG, implicitly saves, installs or downloads.

Runnable linear synthetic example: `examples/reference_mapping_validation.py`.
Tests cover real fit/map donor separation, withheld class, threshold/metric hand
oracles, categorical/zero/NA/axis preservation, infeasible rules, perturbation
invariance, memory preflight and existing tie contracts. These establish code
behavior, not real-dataset accuracy, generalization, or biological validity.
