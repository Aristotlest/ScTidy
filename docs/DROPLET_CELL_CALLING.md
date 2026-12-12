# Raw-droplet calling: bounded multinomial emptyDrops-based subset

This native Python implementation identifies **non-empty droplets**, not verified
viable single cells. It is not a fixed-UMI filter, an ambient-correction method,
or a full DropletUtils replacement. No matrix/metadata is changed; no filtering
or saving occurs automatically. Use **unfiltered droplet counts** from a declared
capture library, not a previously cell-called matrix.

## API

```python
from sctidy.qc.cell_calling import call_droplet_cells, select_droplet_cells

result = call_droplet_cells(
    droplets, raw_droplets=True, source='X', library_column='capture',
    lower=100, retain=float('inf'), null_model='multinomial',
    n_iter=10000, random_seed=42, batch_size=256, test_ambient=False,
)
is_cell = select_droplet_cells(result, fdr_cutoff=0.001)
# Explicitly opt into a separate object only if desired:
# cells = droplets[is_cell.to_numpy()].copy()
```

`sctidy_object.call_droplet_cells` is the wrapper method.
`sctidy_object.call_droplet_cells` / `.call_droplet_cells` forwards to the same tests.
Both AnnData and sctidy_object are accepted. `source` is explicitly `X`,
`layer:<key>`, or `raw`; **`raw_droplets=True` is an independent declaration** of
unfiltered data, not an instruction to read AnnData.raw. An explicit `raw` source
uses its own feature IDs and axis, even when main var has been subsetted.
Library labels must be complete nonblank strings (including declared categorical
levels); observed libraries are computed independently. Biological sample/donor
is not necessarily a capture library. All droplets in a capture must be supplied
together, with unique exact string barcode IDs; no ID normalization is performed.

Counts must be finite, nonnegative integers. Stored sparse fragments are checked
before duplicate coalescing; counts and sums must fit int64. The selected source
must not be registered as non-counts. Unknown registered provenance is recorded
as `source_kind=unknown`: integer validation cannot establish raw provenance.
Backed matrices require explicit `to_memory()`. No count rounding is provided.
The current numerical scope restricts each droplet total to <=2^31-1.

## Statistical contract

1. Independently within each observed capture, pool counts from droplets with
   `Total <= lower` (zero droplets contribute zero). `lower` is a positive integer.
   Genes with zero counts throughout that capture are inactive and have true
   zero ambient probability. The full selected feature axis is returned.
2. Fit Simple Good-Turing using log-frequency spacing regression and the
   Gale–Sampson empirical-to-smoothed switch (confidence factor 1.96). When active
   genes are absent from the pool, unseen mass is `N1/N`, divided equally among
   those genes. At least two distinct positive pooled counts are required.
   If unseen active genes exist but no singleton mass is available, **fail**:
   unlike upstream `.safe_good_turing`, no pseudo-feature/1/N repair is applied.
   When all active genes are observed, condition the positive Good-Turing
   probabilities on that finite support (normalize to one). This also explicitly
   differs from edgeR's unallocated unseen mass in finite fully-observed support.
3. Under the explicitly supported **multinomial** null, condition on each total.
   Use full multinomial log-likelihood including the factorial coefficient;
   simulate the null and count likelihoods <= the observation. Near-ties within
   `64 * eps * max(1, |log(total!)|, total)` are conservatively counted in the tail.
   Shared draws for equal totals are valid conditional-null draws, not independent
   per-barcode simulations. No Dirichlet-multinomial or estimated-alpha support.
4. Monte Carlo `p_value = (hits + 1)/(n_iter + 1)` (upstream `PValue`); `Limited=True` means zero hits,
   hence the minimum reportable p-value. `Limited=False` does not imply absence
   of Monte Carlo uncertainty. Batch size is capped by 1,000,000 draw elements
   (or one feature-length vector when that axis itself exceeds the cap). Working
   draws are batch-by-active-genes, never whole-raw-matrix dense arrays or
   draws-by-all-barcodes arrays. Runtime scales with unique tested totals.
5. Apply BH **within each capture**, only to rows with `Total > lower`.
   Explicit retention uses **`Total >= retain`** following the inspected upstream
   source (not its prose's strict 'above'). Those rows enter BH with p=0, while
   their reported Monte Carlo `p_value` is preserved. Thus BH on displayed `p_value`
   alone will not reproduce `fdr` when retention is active. `retain` must exceed
   `lower`; infinity disables retention. There is **no automatic knee**.
6. By default test only `Total > lower`. With `test_ambient=True`, also test
   positive low-count droplets for diagnostics, but exclude them from BH. Such
   in-sample ambient diagnostics are not independent validation of the fitted
   ambient profile. Zero-count droplets remain untested.

Seeds derive from the master seed and SHA-256 of the exact capture label via
NumPy SeedSequence. Adding/reordering other captures does not change a capture's
results. Identical count data in dense or sparse form give identical results.
NumPy/SciPy versions and batch-size choices may affect simulation reproducibility;
no bitwise equivalence with R RNG or DropletUtils's simulation strategy is claimed.

## Result tables

- **statistics**: exact original obs index/order; `library` preserves its input
  dtype; `Total`, `Tested`, `Retained`, `log_prob`, `p_value`, nullable-boolean
  `Limited`, `fdr`. `log_prob`/`p_value`/`fdr` are the upstream EmptyDrops
  `LogProb`/`PValue`/`FDR` renamed on the public table; the R oracle compares
  under R's own names. Undefined statistics are NA, not zero. No original obs column
  is overwritten, even when its name matches an output name.
- **ambient**: long table `library`, `feature_id`, `pooled_counts`, `active`,
  `probability`, including inactive true zero genes per capture.
- **support**: library sizes, ambient droplet/count support, active features,
  tested/BH family sizes and retention counts.
- **parameters**: method version, source/provenance, capture column, declaration,
  thresholds, null model, iterations, master/derived seed, requested batch size,
  ambient diagnostic flag and p-value floor. This is a table, not an uns write.

Selection is a separate boolean mask: `fdr <= fdr_cutoff`; NA is False. The testing API
has no FDR threshold. Retained rows have FDR zero by declared assumption; such
assumptions can materially affect other adjusted values. FDR is a model-based,
per-library error criterion, not an individual probability that a barcode is a
cell, and not necessarily a combined-study FDR guarantee. Invalid ambient models,
contaminated low-count pools, damaged cells and fragments can invalidate the
biological interpretation. Run downstream QC separately.

At n_iter=10000 the floor is ~0.0001. BH can make a floor-limited barcode
non-significant at FDR=0.001 when many hypotheses are tested. Inspect Limited
among non-selected tested rows and increase iterations when needed; Monte Carlo
uncertainty remains above the floor too. Thresholds are scientific choices,
not inferred silently. Unsupported/small ambient pools fail explicitly, even if
an explicit retain threshold would otherwise select high-total droplets.

## Provenance and validation

Pinned source versions, URLs, hashes and GPL notices are shipped under
`licenses/dropletutils/`. The reference is the Bioconductor 3.20 release:
DropletUtils 1.26.0 emptyDrops/testEmptyDrops, ambientProfileEmpty, the Monte
Carlo counter and barcodeRanks, along with edgeR 4.4.2 Good-Turing R wrapper and
C core. The port was first written against development snapshots (DropletUtils
1.33.2, edgeR 4.99.12); the followed code is identical in the release except that
release testEmptyDrops defaults to `alpha=NULL` (estimated Dirichlet-multinomial)
where the snapshot defaulted to `alpha=Inf`. This implementation corresponds to
an explicit `alpha=Inf`. This is a limited adaptation under GPL-3.0-or-later;
no R is needed in production. barcodeRanks was not ported: a faithful validated
knee is outside this bounded scope, and no total-count heuristic impersonates it.
No `by.rank`, known-empty overrides, ignore threshold, rounding, DM, automatic
filtering, ambient correction or saving is implemented.

`tests/qc/test_sc_cell_calling.py` uses synthetic counts, independent factorial
multinomial exact enumeration and BH/retention oracles.
`tests/qc/test_sc_cell_calling_r_oracle.py` runs DropletUtils 1.34.0 / edgeR 5.0.0
(Bioconductor 3.24, R 4.6.2; `emptyDrops(..., alpha=Inf)`, whose default is still
`alpha=NULL`) on synthetic counts.
Good-Turing proportions, the ambient profile, `Total`, `LogProb`, the NA pattern
(ambient exclusion), retention and BH agree to rtol 1e-12 (fully observed support
compared after the documented renormalization). Monte Carlo p-values are not
bitwise comparable; they agree within a predeclared binomial bound
(5 standard errors of the difference plus 2/(n_iter+1)), and calls at FDR 0.001
agree on the strong-cell and null groups. The linear example
is `examples/droplet_cell_calling.py`. Source archives and execution logs are kept
with the local validation artefacts (not distributed).
