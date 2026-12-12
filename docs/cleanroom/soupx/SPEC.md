# Clean-room method specification: ambient RNA estimation and correction (SoupX method)

Stage 1 deliverable ("specification author"). Target: a GPL-3 Python module for scTidy,
importable as `sc_ambient_rna`, implementing the method of Young & Behjati (GigaScience
2020;9(12):giaa151). This document contains no SoupX source code and no scTidy-port code.
Every rule is tagged with its origin:

- `[P:x]` paper main text, section/equation x; `[S:x]` paper Supplementary Methods, eq./section x
- `[H:fn]` CRAN SoupX 1.6.2 reference manual, prose/Usage of help page `fn`; `[V]` CRAN vignette prose
- `[T:test_name]` scTidy black-box test (file given in §1.0); `[D]` scTidy docs page AMBIENT_RNA.md
- **DESIGN DECISION** = not fixed by any allowed source; chosen here; listed again in §5.

Scope: profile estimation, known-negative (manual) contamination estimation, automatic
estimation, subtraction-based correction (cell-level and cluster-level), optional stochastic
rounding. Out of scope: the `soupOnly` and `multinomial` correction methods [H:adjustCounts],
the per-cell hierarchical Bayes model [S:S5–S9], plotting, file I/O, R subprocesses.

> **Naming note (2026-12-01).** This specification is a frozen Stage-1 artifact and keeps the
> parameter and column names in force when it was written. The public API has since been renamed
> (see `docs/API_PARAMETER_DECISIONS.md`); the rules themselves are unchanged. Read the old names
> below as follows:
>
> | Name in this document | Current public name |
> |---|---|
> | `capture_key` | `capture_column` |
> | `cluster_key` | `cluster_column` |
> | `marker_fdr` | `marker_fdr_cutoff` |
> | `rho_max_fdr` | `rho_fdr_cutoff` |
> | `seed` (`correct_ambient_counts`) | `random_seed` |
> | markers/evidence table column `gene` | `gene_id` |
>
> Current signatures: `docs/FUNCTIONS.md` and `docs/AMBIENT_RNA.md`.

---

## 0. Notation

Within one capture (= channel/batch) k:

- `n[g,c]` raw UMI count of gene g in droplet/cell c; `N[c] = Σ_g n[g,c]` (cell total over the
  **full selected-source gene axis**).
- `b[g]` ambient (soup) fraction of gene g, `Σ_g b[g] = 1` [S:Notation].
- `ρ[c]` contamination fraction of cell c, `0 ≤ ρ < 1`. Expected ambient counts
  `o[g,c] = N[c]·ρ[c]·b[g]` [P:Eq.3]; observed `n = m + o` [P:Eq.2], m = endogenous counts.
- Cluster P is always the pair (capture, cluster label): identical cluster labels in different
  captures are different clusters [D "Clusters are nested within capture"].

All estimation and correction is carried out **independently per capture**; nothing is pooled
across captures [P "experiment specific"; S "global contamination fraction present in a channel";
T:test_profiles_separate_axes_nonmutation, T:test_capture_isolation_and_axis_reordering].

---

## 1. Public API contract (black-box, from scTidy docs/tests)

### 1.0 Contract sources
Tests: `<snapshot>/tests/test_sc_ambient_rna.py` (abbrev. **A**) and
`<snapshot>/tests/test_ambient_rna_auto.py` (abbrev. **B**); docs
`<snapshot>/docs/AMBIENT_RNA.md`; examples `ambient_rna_correction.py`,
`ambient_rna_auto.py`. The module must be importable as `sc_ambient_rna` and must export the
four public functions **and** the four test-visible private helpers in §1.6 (the tests import them).

### 1.1 Shared input rules (all four functions)
Keyword-only after the first positional argument (`raw` or `cells`).

| Rule | Behaviour | Evidence |
|---|---|---|
| Input object | AnnData, or a ScTidyObject that unwraps to AnnData. Backed AnnData → `ValueError` asking for explicit `to_memory()`. | [D Inputs] |
| `source` | Required string: `'X'`, `'layer:<key>'` or `'raw'` (= `AnnData.raw`, with **its own** gene axis). Output gene axis follows the selected source (e.g. `raw` with 3 genes on a 2-gene object → 3 output columns). | A:test_exact_matching_and_sources; B:test_sources_and_exact_correction_subset |
| Count provenance | Accepted iff `uns['sctidy']['sources'][source]['kind'] == 'counts'`, or the source is unregistered and `counts_source=True`. A registered non-`counts` kind → `ValueError` **even with** `counts_source=True`. Unregistered and `counts_source=False` → `ValueError`. | A:test_exact_matching_and_sources; B:test_provenance_labels_and_mismatch[noncounts] |
| Count values | Dense or scipy sparse; finite, ≥ 0, integer-valued (float dtype with integral values allowed). Bool dtype, any non-integer (0.5), negative or NaN → `ValueError`/`TypeError`. | A:test_invalid_input |
| IDs | `obs_names` and `var_names` unique, non-empty strings; else `ValueError`. | A:test_invalid_input[duplicate,badid]; B:[duplicate_cell,duplicate_gene] |
| `capture_key` / `cluster_key` | Must name existing, **distinct** `obs` columns; labels must be non-missing strings (string `'0'` valid; numeric labels → `ValueError`, never coerced). | A:test_invalid_options[cluster_key absent], A:test_invalid_input[missingcap]; B:test_options[cluster_key='capture'], B:test_provenance_labels_and_mismatch[numeric,na,missing] |
| Booleans | Never accepted where a number is expected (rho, thresholds, seeds, budgets). | A:test_invalid_rho, A:test_invalid_options; B:test_options |
| Non-mutation | No input matrix, layer, `raw`, `obs`, `var`, `uns`, profile dict, mask, gene-set dict, registry or file is modified; returned containers are **deep, detached copies** (nested lists/dicts in `obs`, profile tables, `params`, mask `attrs`). Global NumPy RNG state unchanged. No files written. | A:test_profiles_separate_axes_nonmutation, test_nested_obs_metadata_detached, test_nested_profile_estimate_mask_and_params_detached, test_fraction_rounding_rng_memory; B:test_recovery_direction_correction_and_nonmutation |

**Cell↔raw provenance check** (shared by the three cell-level functions) [D Inputs; A:test_exact_matching_and_sources; B:test_provenance_labels_and_mismatch]:
every cell barcode must exist in the profile's raw membership, with the **same capture**, the
selected source must have **exactly the same gene set** as the raw source (order may differ;
align by label; missing genes, including zero-profile genes, → `ValueError`), and each cell's
count row must have the same canonical fingerprint as its raw row (§2.1). Cell capture labels
absent from the profile columns, or duplicated profile columns → `ValueError`
[A:test_cell_reorder_capture_failure_and_zero_mle]. Cell order and gene order of the input are
free; outputs follow input order [A:test_profiles_separate_axes_nonmutation (gene reorder),
A:test_cell_reorder_capture_failure_and_zero_mle (cell reorder)].

### 1.2 `estimate_ambient_profile(raw, *, source, capture_key, raw_unfiltered, counts_source=False, called_cells=None, soup_range=(0, 100))`
- `raw` must be the full unfiltered droplet universe; `raw_unfiltered` must be literally `True`
  (explicit declaration), else `ValueError` [A:test_unattainable_and_strict_bounds].
- `soup_range=(lower, upper)`: two finite non-bool numbers, `0 ≤ lower < upper`; else
  `ValueError` (`(True,100)`, `(100,100)` rejected) [A:test_unattainable_and_strict_bounds].
- `called_cells`: optional iterable of barcodes excluded from the ambient pool; unknown barcodes
  → `ValueError` (DESIGN DECISION). Omitted → cells within the UMI bounds are pooled (matches
  [H:estimateSoup], which does not exclude cells).
- Any capture whose pool has zero total counts (no droplet in range, e.g. `(20,21)`) → `ValueError`.
- Returns one dict:
  - `'profile'`: `DataFrame`, index = all genes of the selected source (source order), columns =
    capture labels (lexically sorted, DESIGN DECISION), values `b[g]` incl. exact zeros.
    Fixture A expected value: `[[.5,.5],[.5,.5],[0,0]]`.
  - `'counters'`: `DataFrame` indexed by capture with at least `n_droplets` (pooled droplets),
    `total_counts` (pooled UMIs), `n_excluded_called` (DESIGN DECISION for the latter two).
    `soup_range=(0,20)` on fixture A without `called_cells` → `n_droplets == [2, 2]`.
  - `'raw_membership'`: `DataFrame`, one row per raw barcode (index), columns `capture`,
    `fingerprint` (§2.1). Scales with barcode count, not matrix size.
  - `'params'`: dict with source, capture_key, soup_range, counts_source, n_genes, gene order.

### 1.3 `estimate_ambient_contamination(cells, *, profile, negative_gene_sets, cell_mask, source, capture_key, counts_source=False)`
- `negative_gene_sets`: non-empty `dict[str, list[str]]`; every gene must exist; a gene repeated
  within a set → `ValueError` (DESIGN DECISION).
- `cell_mask`: `DataFrame` of dtype `bool`, index **exactly equal (same order)** to
  `cells.obs_names`, columns **exactly equal (same order)** to the dict keys. `True` = the set is
  biologically not expressed in that cell. Non-bool (e.g. int), reordered index → `ValueError`
  [A:test_poisson_ratio].
- The same (gene, cell) pair selected via two overlapping `True` sets → `ValueError`
  [A:test_zero_cells_and_expansion_exhaustion].
- Estimator §2.2. Expected support `E_k == 0` in any capture → `ValueError` whose message contains
  `'zero support'` (includes all-False masks and zero-profile genes) [A:test_poisson_ratio].
  `ρ_k ≥ 1` → `ValueError` whose message contains `'rho'`; never clipped
  [A:test_cell_reorder_capture_failure_and_zero_mle]. `O_k = 0` with `E_k > 0` → `ρ_k = 0`.
- Returns dict: `'estimates'` (`DataFrame` indexed by capture; columns `rho`, `observed`,
  `expected`, `status='estimated'`, `supported=True` — the last two are DESIGN DECISION so that
  correction can consume both estimator outputs uniformly), `'cell_mask'` (deep copy incl.
  `attrs`), `'params'` (deep copy of gene sets; `'ci': None` — no interval is reported
  [A:test_poisson_ratio]), `'profile'` (deep copy of the input profile dict).
- Fixture A, mask `neg=[T,F,F,T]`, set `{'neg':['g1']}` → `rho == [0.1, 0.2]` (captures A, B).

### 1.4 `auto_estimate_ambient_contamination(cells, *, profile, source, capture_key, cluster_key, counts_source=False, tfidf_min=1.0, soup_quantile=0.9, max_markers=100, marker_fdr=0.01, expression_cut=0.9, maximum_contamination=0.8, rho_max_fdr=0.2, prior_rho=0.05, prior_sd=0.10, credible_level=0.95, min_cluster_cells=1, min_expected=1.0, min_evidence=1, max_dense_bytes=64*2**20)`
Defaults follow [H:autoEstCont] (`tfidfMin=1`, `soupQuantile=0.9`, `maxMarkers=100`,
upper `contaminationRange=0.8`, `rhoMaxFDR=0.2`, `priorRho=0.05`, `priorRhoStdDev=0.1`) and
[H:quickMarkers] (`FDR=0.01`, `expressCut=0.9`). Parameter validation (`ValueError`)
[D Automatic; B:test_options]: `tfidf_min`, `expression_cut`, `prior_rho` finite ≥ 0;
`soup_quantile ∈ [0,1]`; `marker_fdr, rho_max_fdr ∈ (0,1]`; `credible_level ∈ (0,1)`;
`0 ≤ prior_rho < maximum_contamination < 1`; `prior_sd` finite > 0; `min_expected` finite > 0;
`max_markers, min_cluster_cells, min_evidence, max_dense_bytes` positive non-bool integers.

Returns one dict (no count matrix) [D Automatic]:
- `'estimates'`: index = capture (sorted lexically); columns `rho, rho_low, rho_high, status,
  supported (bool), n_markers, n_evidence, low_support (bool)`.
  `status ∈ {'estimated', 'zero_counts', 'insufficient_clusters', 'no_markers',
  'no_valid_evidence', 'insufficient_evidence'}` (`'estimated'` label is a DESIGN DECISION;
  the five failure labels are fixed by B:test_unsupported_zero_and_true_zero). Unsupported →
  `rho, rho_low, rho_high = NaN`, `supported=False`; never a fallback value.
- `'markers'`: one row per (capture, gene) that is significant in ≥1 cluster; columns
  `capture, gene, cluster, tfidf, cluster_frequency, global_frequency, qval, ambient_prob,
  ambient_threshold, rank, selected (bool)` (B:test_hand_tfidf_and_poisson_source_expressions
  reads `gene, cluster, tfidf, global_frequency, qval`).
- `'evidence'`: one row per (capture, selected gene, cluster in that capture); columns
  `capture, gene, cluster, observed, expected, ratio, rho_rank, min_cell_q, eligible (bool),
  reason, posterior_shape, posterior_rate` (posterior NaN where not eligible).
  `reason ∈ {'eligible', 'own_marker_cluster', 'endogenous_evidence', 'min_cluster_cells',
  'min_expected'}`; first failing rule in that order wins (own-cluster first: B:test_recovery_...).
- `'params'` (all settings), `'profile'` (detached deep copy of the input profile dict).
- Tables are canonically sorted and have a fresh `RangeIndex`, so results are **bit-identical
  under any cell/gene permutation of the input** and per-capture results do not depend on other
  captures [B:test_capture_isolation_and_axis_reordering]. Sort: markers by (capture, rank);
  evidence by (capture, marker rank, cluster label). Sum in a canonical order (cells sorted by
  barcode, genes by profile order) to make this exact (DESIGN DECISION).
- Memory pre-flight before **any** densification (`toarray` must not be called first), per capture:
  `8·(12·G·K + 12·C + 12·G + 12·max_markers·K)` bytes (G genes, K clusters, C cells);
  exceeding `max_dense_bytes` → `MemoryError` [D Automatic; B:test_memory_preflight].

### 1.5 `correct_ambient_counts(cells, *, profile, contamination, source, capture_key, counts_source=False, cluster_key=None, round_to_int=False, seed=0, max_dense_bytes=64*2**20)`
- `contamination` (one of) [D Inputs; A:test_invalid_rho; A:test_exact_matching_and_sources]:
  1. finite non-bool real scalar, `0 ≤ ρ < 1`;
  2. `pandas.Series` of finite floats with index **exactly equal (same order)** to `obs_names`;
  3. the dict returned by either estimator, or `{'estimates': <subset>, 'profile': <same profile>}`.
     Its capture IDs must equal the cells' capture set exactly; otherwise `ValueError` containing
     `'capture IDs'` [B:test_sources_and_exact_correction_subset]. Any capture with
     `supported=False`/non-`'estimated'` status or non-finite rho → `ValueError` containing
     `'unavailable'` [B:test_unsupported_zero_and_true_zero]. Its `'profile'` must equal the passed
     profile (same profile table and raw membership) else `ValueError` (DESIGN DECISION).
  Rejected: `True, False, -0.1, 1, 1.1, nan, inf, '0.1', list`. No clipping.
- Any ρ > 0.5 → exactly **one** `UserWarning` per call [A:test_unattainable_and_strict_bounds].
- `round_to_int`: bool only; `seed`: non-negative non-bool int (`True`, `-1` rejected);
  `max_dense_bytes`: positive non-bool int; temporary dense vectors are budgeted as
  `8 bytes · 8 vectors · max(n_cells, n_genes)` (DESIGN DECISION); exceeding → `MemoryError`
  [A:test_fraction_rounding_rng_memory (`max_dense_bytes=1`)].
- Returns one dict [D Allocation]:
  - `'corrected_counts'`: `scipy.sparse.csr_matrix`, dtype float64, shape and axis order of the
    selected source as given; explicit zeros eliminated; `0 ≤ out ≤ in`; no new non-zeros.
  - `'obs'`: deep, detached copy of `cells.obs` (equal under `assert_frame_equal`).
  - `'diagnostics'`: per cell (index obs_names): `rho, target_removed (=ρN), unrounded_removed,
    actual_removed (after rounding), target_minus_actual`.
  - `'capture_diagnostics'`: per capture: `target_removed, actual_removed,
    allocation_unallocated, unallocated` (unallocated = target − unrounded actual).
  - `'profile'`, `'params'`: deep copies / settings.

### 1.6 Test-visible private helpers (signatures fixed by imports in A and B)
- `_alloc(target, limits, weights) -> (allocated: ndarray, remainder: float)` — §2.4.1.
- `_bh(pvalues) -> ndarray` — Benjamini–Hochberg adjusted values, identical to R
  `p.adjust(method='BH')`: sort ascending, `q_(i) = min_{j≥i} min(1, p_(j)·n/j)`, restore order.
- `_gamma_parameters(mode, sd) -> (shape, rate)` — §2.3.4.
- `_ambient_mixture(observed, expected, prior_rho, prior_sd, maximum_contamination,
  credible_level) -> (mode, low, high, shapes, rates)` — §2.3.5; `shapes`, `rates` are arrays
  (one per pair) so that `shapes[0] == shape+7` is testable.

---

## 2. Mathematical method

### 2.1 Ambient profile [P:Eq.1; S:S1; H:estimateSoup]
For capture k, pool `D_k = {droplets d in capture k : lower < N[d] < upper} \ called_cells`
(strict inequalities as in [H:estimateSoup] "excluding endpoints"; the paper uses an inclusive
window `α_l ≤ N ≤ α_u` with 2 and 10 in its analyses [S] and `< N_emp` in [P]; scTidy follows the
help/ docs strict window with default (0,100) [D; A:test_unattainable_and_strict_bounds]).

    b_k[g] = Σ_{d∈D_k} n[g,d] / Σ_{d∈D_k} N[d]

**Fingerprint** (DESIGN DECISION): SHA-256 hex of the canonical row representation: the
non-zero entries of the droplet's count row ordered by the raw source's gene order, serialised as
little-endian int64 pairs `(gene_position, count)`. Cells are fingerprinted the same way after
label-aligning their genes to the raw gene order, so gene reordering does not change it, while
any count change does [A:test_exact_matching_and_sources (mode 'counts')].

### 2.2 Known-negative (manual) estimator [P:Eq.4; S:S2, S:S4; H:calculateContaminationFraction]
Let `Ω_k = {(g,c) : c in capture k, cell_mask[c,s] is True for set s ∋ g}`. Under
`n[g,c] ~ Poisson(ρ·N[c]·b[g])` for `(g,c) ∈ Ω` the maximum-likelihood estimate (equivalently
the intercept-only Poisson GLM with offset described in [H:calculateContaminationFraction]) is

    O_k = Σ_{Ω_k} n[g,c],   E_k = Σ_{Ω_k} N[c]·b_k[g],   ρ_k = O_k / E_k     [S:S4]

Errors as §1.3. No interval (the R function reports one; scTidy deliberately does not).
Worked example (fixture A): capture A, cell c1 `[1,19,0]`, `b(g1)=.5`: `ρ = 1/(20·.5) = .1`;
capture B, cell c4 `[2,18,0]`: `ρ = 2/10 = .2`.

### 2.3 Automatic estimator [P "automated alternative"; S "Automated estimation"; H:autoEstCont; H:quickMarkers; V "The automated method"]
Per capture k with cells `C_k`, clusters `K_k` (labels within the capture). Status checks in
order: `Σ N = 0` → `zero_counts`; `|K_k| < 2` → `insufficient_clusters` (DESIGN DECISION:
threshold 2, since markers require ≥2 groups) [B:test_unsupported_zero_and_true_zero].

**2.3.1 Marker statistics (tf-idf)** [S: tf-idf, ref. 15; H:quickMarkers; H:autoEstCont Details]
- Binarise: `e[g,c] = n[g,c] > expression_cut` (strict).
- `d[g,P] = Σ_{c∈P} e[g,c]`, `D[g] = Σ_{c∈C_k} e[g,c]`, `tf = d/|P|`,
  `global_frequency = D/|C_k|`, `idf = log(|C_k| / D)` (natural log),
  `tfidf = tf · idf`; genes with `D = 0` have `tfidf = 0` (not NaN). This matches the help
  statement that cut-off t means `globalFreq < exp(−t / freqInCluster)`.
- Hypergeometric upper tail `p[g,P] = P[X ≥ d[g,P]]`, X ~ Hypergeom(population `|C_k|`,
  successes `D[g]`, draws `|P|`); `qval` = `_bh` over **all genes** within each (capture, cluster).
- Significant pairs: `qval < marker_fdr`. No top-N truncation (all significant pairs compete).
- Per gene keep the significant cluster with maximal tfidf (ties: lexical cluster label) =
  the gene's "own marker cluster". `rank` = 1-based order by tfidf descending, ties by gene ID
  then cluster label, computed before ambient filtering.

**2.3.2 Marker selection**
- `ambient_threshold = quantile(b_k over all genes incl. zeros, soup_quantile)`, linear
  interpolation (numpy default = R type 7).
- `selected` = `tfidf > tfidf_min` (strict) **and** `b_k[g] > ambient_threshold` (strict;
  consequently `soup_quantile=1` selects nothing [B:test_endogenous_poisson_exclusion_and_strict_quantile]),
  then the first `max_markers` such genes by rank. None → `no_markers`.
- Note: [H:autoEstCont] says "at or above" the quantile and the paper's text says the 99th
  quantile; the strict rule and 0.9 default are the scTidy contract (difference only at ties).

**2.3.3 Exclusion of endogenously expressing clusters** [S:S3; H:estimateNonExpressingCells; V; P:Fig.S1]
For each selected gene g and each cell c in the capture: `λ = N[c]·b_k[g]·maximum_contamination`,
`p[c] = P[X ≥ n[g,c]]`, X ~ Poisson(λ) (`p = 1` when `n = 0`); `q = _bh(p over all cells of the
capture)`. For each cluster P: `min_cell_q = min_{c∈P} q[c]`. Pair (g,P) eligibility, first failing
rule gives `reason`:
1. P is g's own marker cluster → `own_marker_cluster` (always excluded; extra safeguard beyond the
   paper, which relies on the test alone).
2. `min_cell_q < rho_max_fdr` → `endogenous_evidence` (whole cluster excluded if any cell is
   significant [S]; [V] "exclude any cluster where even one ...").
3. `|P| < min_cluster_cells` → `min_cluster_cells`.
4. `expected < min_expected` → `min_expected` (DESIGN DECISION: `≥` passes).
Pair statistics: `observed = Σ_{c∈P} n[g,c]`, `expected = b_k[g]·Σ_{c∈P} N[c]` (exposure at ρ=1),
`ratio = observed/expected`, `rho_rank` = 1-based ascending ratio order within (capture, gene),
ties by cluster label; diagnostic only. Zero eligible pairs → `no_valid_evidence`; fewer than
`min_evidence` → `insufficient_evidence`; `low_support = n_evidence < 10` (fixed constant).

**2.3.4 Prior** [S "γ distribution prior with mean (SD) of 0.05 (0.1)"; H:autoEstCont "Mode of gamma distribution prior"; V "parametrised by its mean"]
The sources disagree (mean vs mode). scTidy contract (B:test_analytical_gamma_poisson):
`prior_rho` is the **mode** m and `prior_sd` the SD s of Gamma(shape α, rate β). Solving
`(α−1)/β = m`, `α/β² = s²`:

    β = (m + sqrt(m² + 4 s²)) / (2 s²),   α = 1 + m·β

(`m = 0` gives the exponential prior α = 1, β = 1/s). Check: m=.05, s=.1 → β ≈ 12.8078,
α ≈ 1.64039.

**2.3.5 Posterior per pair and aggregation** [S "posterior ... most likely value"; V "peak of the average across all these distributions"]
Likelihood `observed ~ Poisson(ρ·expected)`; conjugate posterior
`Gamma(α_i = α + observed_i, β_i = β + expected_i)` for each eligible pair i. Aggregate as the
equal-weight **mixture** (arithmetic mean) of the posterior densities, truncated to
`[0, maximum_contamination]`:

    f(ρ) ∝ (1/n) Σ_i Gamma_pdf(ρ; α_i, β_i),   0 ≤ ρ ≤ ρmax

- `rho` = mode of f on `[0, ρmax]`: evaluate 1001 equally spaced probes including both ends;
  refine around the best probe with a bounded scalar maximiser on the bracket formed by its
  neighbours (absolute tolerance ≤ 1e-10); return the refined point only if its density is
  strictly greater than the probe's, so boundary modes are returned **exactly** (e.g. 0).
  No lower bound of 0.01 (R's `contaminationRange` default lower end) is imposed (DESIGN DECISION).
- Equal-tailed credible interval at level L using the analytic mixture CDF truncated to the range:
  `F(t) = Σ_i G_i(t) / Σ_i G_i(ρmax)` (G_i = Gamma CDF); `rho_low = F⁻¹((1−L)/2)`,
  `rho_high = F⁻¹((1+L)/2)` via bracketed root finding (tolerance ≤ 1e-12). This is not the R
  output (which reports grid-based summaries); no parity claimed.
- Analytic checks (B:test_analytical_gamma_poisson, test_equal_weight_mixture_analytic_cdf):
  single pair (7, 100), m=.05, s=.1 → mode `(α+6)/(β+100)` within 1e-7; interval equals
  `Gamma.ppf([.025,.975]·G(.8))`; pair (0,100) with m=0 → mode exactly 0 and `0 < low < high`;
  pairs obs `[0,4,40]`, exp `[100,60,200]`, L=.9 → `F(low)=.05`, `F(high)=.95`, mode equal to
  the 10001-point grid argmax within 1e-4.

### 2.4 Correction [P:Eq.5 and following; S "Correcting cell expression profiles", S:S10; H:adjustCounts; H:alloc; H:expandClusters; V]
Naive `max(n − ρNb, 0)` under-corrects [S]; the method instead removes exactly `ρ·N` counts per
cell (or per cluster) subject to `0 ≤ removed ≤ observed`, filling genes in order of
`n[g]/b[g]` ("buckets") and distributing the remainder proportionally to `b[g]` [S] — the
constrained multinomial MLE. This is the weighted capped allocation below.

**2.4.1 `_alloc(T, L, w)`** (water-filling; my formulation of [S] and [H:alloc]):
inputs `T ≥ 0`, capacities `L_i ≥ 0`, weights `w_i ≥ 0` (not necessarily normalised).
Active set `A = {i : w_i > 0 and L_i > 0}`. If `A` empty → `x = 0`, remainder `T`. If
`T ≥ Σ_A L_i` → `x_i = L_i` on A, 0 elsewhere, remainder `T − Σ_A L_i`. Otherwise find
`λ > 0` with `Σ_{i∈A} min(L_i, λ·w_i) = T` (sort A by `L_i/w_i` ascending, saturate buckets
while the proportional share exceeds capacity, recompute λ on the rest), `x_i = min(L_i, λ w_i)`,
remainder 0. Zero-weight buckets never receive counts (the help notes R's version can yield
NaN in such edge cases; scTidy returns finite values and an explicit remainder). Required
results (A:test_alloc_independent): `_alloc(6,[1,10,10],[.8,.1,.1]) → ([1,2.5,2.5], 0)`;
`_alloc(5,[1,100],[1,0]) → ([1,0], 4)`; `(0,[2],[1])`, `(4,[0],[1])`, `(3,[2],[0])` → finite with
`sum + remainder == target`.

**2.4.2 Cell mode** (`cluster_key=None`): for each cell, `x[·,c] = _alloc(ρ_c N_c, n[·,c], b_k)`;
`allocation_unallocated` accumulates remainders.

**2.4.3 Cluster mode** [P "performing the correction on counts aggregated at the cluster level";
S:S10 and redistribution paragraph; H:expandClusters]: for each cluster P (within capture):
1. `T_P = Σ_{c∈P} ρ_c N_c` (equivalently `ρ_P·Σ N` with count-weighted `ρ_P`, [S:S10]);
   aggregated counts `n[g,P] = Σ_{c∈P} n[g,c]`; `X[g,P], r_P = _alloc(T_P, n[·,P], b_k)`;
   `r_P` adds to `allocation_unallocated`.
2. Expansion per gene g, cell weights `w_c = ρ_c N_c` (expected soup counts; [S] "weights given by
   n.c ρc"; [H:expandClusters] "number of expected soup counts for each cell"):
   - full removal (`X[g,P] ≥ n[g,P] − 1e-9·max(1, n[g,P])`, tolerance a DESIGN DECISION):
     `x[g,c] = n[g,c]` for every c∈P, **including zero-weight cells**;
   - otherwise `x[g,·] = _alloc(X[g,P], n[g,·], w)` over P (zero-weight cells receive nothing;
     an unreachable remainder stays unallocated and is never moved to another gene/cell).
3. `unallocated_capture = target − Σ unrounded removal ≥ 0` (up to 1e-8).
Cluster expansion does not conserve each cell's own target (`actual ≠ ρ_c N_c` in general).

Worked example (A:test_cluster_weighted_expansion; examples/ambient_rna_correction.py): capture A,
c1 `[1,19,0]` ρ=.1, c2 `[9,11,0]` ρ=.4, `b=[.5,.5,0]`: T=2+8=10, aggregate `[10,30,0]` →
`X=[5,5,0]`; weights 2:8 → g1 `_alloc(5,[1,9],[2,8])=[1,4]`, g2 `_alloc(5,[19,11],[2,8])=[1,4]`
→ corrected `[[0,18,0],[5,7,0]]`; capture actual removed 10 (both captures), unallocated 0.
Exhaustion example (A:test_zero_cells_and_expansion_exhaustion): c1 `[0,20,0]` ρ=.2, c2 `[20,0,0]`
ρ=0 → `X=[2,2]`; g1 is held only by the zero-weight cell → capture A `unallocated == 2`,
c2 `actual_removed == 0`. Unattainable profile `b=[0,0,1]`, ρ=.2 → nothing removed,
`unallocated == [8,8]` (A:test_unattainable_and_strict_bounds). ρ=0 → output equals input.

**2.4.4 Output and rounding** [S "round ... with probability" ; H:adjustCounts; V]
`corrected = n − x` (float64). If `round_to_int`: for each stored non-zero entry v,
`floor(v) + Bernoulli(v − floor(v))` using a **local** `numpy.random.default_rng(seed)`, drawing
in CSR order (cells in input order, genes in input order within row) (DESIGN DECISION); this
cannot and need not reproduce R's random stream. Diagnostics: `actual_removed` after rounding,
`unrounded_removed` before; capture `unallocated` computed before rounding.

---

## 3. Acceptance criteria

### 3.1 Existing scTidy tests (blocking)
Both test files must pass unmodified with
`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m pytest
tests/qc/test_sc_ambient_rna.py tests/qc/test_ambient_rna_auto.py -q`, and both example scripts must
run. Key numeric anchors: profile `[[.5,.5],[.5,.5],[0,0]]`; manual rho `[.1,.2]`; cell-level rho
`[.1,.1,.2,.2]`; cluster correction `[[0,18],[5,7]]`; synthetic auto recovery `rho≈[.05,.2]`
within 0.035 and correctly ordered (B:test_recovery_direction_correction_and_nonmutation);
example auto `|rho − 0.1| < 0.04`.

### 3.2 Black-box R oracle (unmodified SoupX 1.6.2)
**Status: BLOCKED at spec time.** SoupX is not installed in any of the available R environments; `requireNamespace('SoupX')` is FALSE, so no R outputs were observed and no numbers
below come from R. Installing it was not authorised in this stage. Once installed in an isolated
library, the oracle operator may only call exported functions on synthetic data; the
implementation team must never view package code.

Fixtures (generated in Python, written as MatrixMarket + TSV, read in R with `Matrix::readMM`;
one `SoupChannel(tod, toc, calcSoupProfile=FALSE)` per capture):
- **R1** = fixture of A (8 droplets, 2 captures).
- **R2** = seeded synthetic: 2 captures × (5000 empty droplets with 1–50 UMIs drawn from a fixed
  2000-gene ambient profile + 600 cells in 6 clusters, each cluster with 20 private marker genes,
  totals 1000–5000 UMIs, true ρ = 0.05 and 0.15 added as Poisson ambient counts).

| ID | Comparison | Python call | R call | Criterion |
|---|---|---|---|---|
| O1 | Profile | `estimate_ambient_profile(called_cells=None, soup_range=(0,u))` | `estimateSoup(sc, soupRange=c(0,u))`, column `est` | max abs diff ≤ 1e-12 (blocking) |
| O2 | Manual rho | `estimate_ambient_contamination` with mask M | `calculateContaminationFraction(sc, sets, useToEst=M)` global rho | rel diff ≤ 1e-6 (blocking; GLM convergence) |
| O3 | Cell-mode subtraction | `correct_ambient_counts(cluster_key=None)`, profile injected via `setSoupProfile` | `adjustCounts(sc, clusters=FALSE, method='subtraction')` | max abs entry diff ≤ 1e-3 and per-cell removed totals ≤ 1e-3 (R `tol=0.001`) (blocking, excluding cells where a zero-profile/zero-weight edge case occurs) |
| O4 | Cluster-mode subtraction | `cluster_key='cluster'` | `adjustCounts(sc, clusters=cl)` | as O3 (blocking on R1, R2) |
| O5 | tf-idf / q-values | internal markers table | `quickMarkers(toc, cl, N=Inf, FDR=0.01, expressCut=0.9)` | on shared (gene, cluster) pairs tfidf diff ≤ 1e-10, q diff ≤ 1e-10 (informational) |
| O6 | Auto rho | defaults (and relaxed `tfidf_min`, `soup_quantile` identically on both sides if needed) | `autoEstCont(sc, doPlot=FALSE)` | both within 0.035 of truth; `|ρ_py − ρ_R| ≤ 0.02` (informational, **no parity claim**: prior parametrisation, range lower bound, strict quantile, own-cluster exclusion and interval definition differ by design) |
| O7 | Rounding | `round_to_int=True`, 200 seeds | `adjustCounts(roundToInt=TRUE)` | distributional only: integers, `0 ≤ x ≤ n`, mean over seeds within 3 SE of unrounded value, same for R |

Every oracle run records script, seeds, R/package versions, max deviations and pass/fail; a
failing blocking criterion is investigated, never resolved by loosening tolerances or changing
method semantics.

### 3.3 Additional invariants (property tests, blocking)
For random valid inputs: `0 ≤ corrected ≤ n`; zeros preserved; per capture
`target = actual_unrounded + unallocated` (±1e-8) and `unallocated ≥ −1e-8`; result invariant to
cell/gene permutation (up to reordering); `ρ = 0` is the identity; per-capture independence;
global RNG state unchanged; inputs unchanged.

---

## 4. Provenance log

Consulted (2026-11-23), all as text/prose; downloaded copies kept outside the cleanroom
(temporary download directory), first 16 hex of SHA-256 in brackets:

1. Young MD, Behjati S. GigaScience 2020;9(12):giaa151, doi:10.1093/gigascience/giaa151,
   PMCID PMC7763177, PMID 33367645. Full text via PMC OAI-PMH
   (`https://www.ncbi.nlm.nih.gov/pmc/oai/oai.cgi?verb=GetRecord&identifier=oai:pubmedcentral.nih.gov:7763177&metadataPrefix=pmc`)
   [8d0af12218a7ea6d]. Used: "The SoupX Method" (Eq. 1–5, cluster-level correction),
   "Properties of Ambient RNA", PBMC section (Poisson test, FDR 0.05), Discussion, Suppl.
   figure legends S1, S4, S5, S10.
2. Supplementary Methods PDF `giaa151-supp.pdf` from `giaa151_supplemental_figures_and_tables.zip`,
   PMC open-data bucket `https://pmc-oa-opendata.s3.amazonaws.com/PMC7763177.1/`
   [61343acb99b4adab]. Used: Notation, count distribution, Eq. S1–S4, S10, automated
   estimation (tf-idf > 1, soup quantile, Gamma prior mean/SD 0.05/0.1, posterior mode),
   correction (bucket filling, redistribution weights n.c·ρc, stochastic rounding).
3. CRAN SoupX 1.6.2 reference manual `https://cran.r-project.org/web/packages/SoupX/SoupX.pdf`
   (dated Date 2022-11-01, Version 1.6.2) [dabbfdf10c0ab46e]: Usage/Arguments/Details prose of
   adjustCounts, alloc, autoEstCont, calculateContaminationFraction, estimateNonExpressingCells,
   estimateSoup, expandClusters, quickMarkers, setContaminationFraction, setSoupProfile,
   SoupChannel. No R source was in this document.
4. CRAN vignette `https://cran.r-project.org/web/packages/SoupX/vignettes/pbmcTutorial.html`
   [21ec850c7edbad55]; prose only — all code chunks were stripped before reading. Used: sections
   "Estimating the contamination fraction", "The automated method", "Estimating non-expressing
   cells", "Correcting expression profile" (rounding example).
5. scTidy black-box contract: the five allowed files listed in §1.0 (temporary snapshot).
   Note: `AMBIENT_RNA.md` contains upstream file/line citations and one paraphrase of an upstream
   expression; these were **not** transferred. The spec's formulas are derived from sources 1–4,
   standard statistics (Poisson MLE, Gamma–Poisson conjugacy, Gamma mode/variance algebra, BH,
   hypergeometric tail, water-filling allocation) and test-observable behaviour.
6. Not consulted: bioRxiv preprint 10.1101/303727 (not needed), the GitHub repository, the
   `ambientRNA_paper` repository, the Docker image.

Isolation statement: during this stage no SoupX source code was read, printed, deparsed or
summarised (no GitHub code files, no `licenses/soupx/*`, no R function bodies,
no installed package R directory — the package is not installed), and no scTidy port code
(`qc/ambient_rna.py` in any location, build/validation copies) or `licenses/soupx/NOTICE.md` was
opened. No R code was executed against SoupX. The local validation directory was not read.

---

## 5. Open design decisions (summary)

1. Capture column order of `profile` (lexical) and `counters` extra columns.
2. Unknown `called_cells` barcodes → error.
3. Row fingerprint canonical form (§2.1).
4. Within-set duplicate genes → error; manual estimates carry `status='estimated'`, `supported=True`.
5. Status label for success (`'estimated'`); `insufficient_clusters` threshold (< 2 clusters).
6. `min_expected` comparison (`≥` passes); `low_support` constant 10; reason precedence.
7. Canonical table sorting and summation order for permutation-exact results.
8. Prior parametrised by mode (scTidy contract) although the paper/vignette say mean.
9. Mode search range `[0, ρmax]` (no 0.01 lower bound), 1001-probe grid + bounded refinement,
   boundary-exact rule; equal-tailed truncated-mixture interval instead of R's summary.
10. Strict `>` soup-quantile filter and strict `> tfidf_min` (help says "at or above").
11. Own-marker-cluster exclusion as an extra safeguard.
12. Full-removal tolerance in cluster expansion; correction memory formula.
13. Rounding RNG draw order and default `seed=0`.
14. Requirement that a contamination dict's `'profile'` equals the passed profile.
15. Whether estimators also warn for ρ > 0.5 (currently: only `correct_ambient_counts` warns).
