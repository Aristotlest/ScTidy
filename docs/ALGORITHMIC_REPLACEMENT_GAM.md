# Scoped R-to-Python replacement: Gaussian cubic-shrinkage GAM

Accepted `gam_k` (`plot_monocle2_gene_trends`, default 10; normalized by `_gam_cs._normalize_cs_k`): it must be an integer (`bool` and non-integers raise `ValueError`); a negative value resolves to 10 and 0-2 to 3 with a warning, following mgcv's `k` handling; 3-30 are used as given; values above 30 raise `ValueError`. k = 3..30 is the validated basis range (see [VALIDATION.md](VALIDATION.md)). TMM extension evidence is kept with the validation records (`docs/validation/gam/EXTENSIONS.md`, not distributed).

scTidy provides a native Python implementation that can replace the corresponding **bounded** R `mgcv::gam()` computation used by the Monocle2 gene-trend wrapper.

This is a scoped algorithm-replacement claim, not a claim that scTidy replaces all of `mgcv`, all GAM families, or all R plotting behavior.

## Replacement claim

For the following exact contract, scTidy's `_r/gam_cs.py` backend is a reasonable native replacement for the corresponding R call:

```r
gam(y ~ s(x, bs = "cs", k = 10), data = data,
    method = "REML", family = gaussian())
```

Contract:

- Gaussian family with identity link;
- one univariate cubic shrinkage spline;
- `bs = "cs"` and `k = 10`;
- intercept plus the smooth;
- unweighted observations;
- finite numeric `x` and `y` after wrapper-level filtering;
- at least 10 distinct finite `x` values;
- REML smoothing-parameter selection;
- independent fit per gene or per gene × State group;
- prediction over the observed finite `x` range;
- no confidence band drawn by the plotting wrapper.

The internal backend source is:

```text
_r/gam_cs.py
```

The Monocle2-facing entry point is:

```text
monocle2_plotting.plot_monocle2_gene_trends(..., smooth_method="gam")
```

The existing default remains LOESS. Selecting `smooth_method="gam"` is explicit.

Plot-level check (2026-11-22): `tests/test_gsea_gene_trends_r_oracle.py` sources
the unchanged `plot_monocle2_gene_trends.R` (live reference R environment: R 4.6.2, mgcv 1.9.5,
ggplot2 4.0.4; first run 2026-11-22 under R 4.4.3, mgcv 1.9-4, ggplot2 4.0.1) and compares the built `geom_smooth(method = "gam")` curves with
the Python curves on R's 80-point `seq(range(x))` grid: grid x at rtol 1e-10,
fitted values within the normalized `1e-5` acceptance limit below (observed
max 2.5e-8 of the per-group curve range, overall/by-State/faceted cases).

## What has been verified

The implementation was accepted against original R output; the original 36-case run below used R 4.5.3 with `mgcv` 1.9-5 from a research library. The frozen references read by the tests are R 4.6.2 / `mgcv` 1.9-5 refits of the same inputs and settings (`Rscript --vanilla`, OpenBLAS 0.3.34; exporters in `tests/fixtures/gam/exporters/`, 2026-11-30); the tests pass at unchanged tolerances. Against the previous R 4.4.3 / `mgcv` 1.9-4 refit, fitted values changed by at most 8.0e-13 for the `k = 10` reference (`tests/data/gam_cs_r_reference.json`), 5.2e-9 for the k = 3..25 native-dimension references and 5.0e-8 for the contract matrix (the earlier R 4.4.3 refit had moved them by at most 4.0e-12); the k > 30 references outside this contract are listed in [VALIDATION.md](VALIDATION.md). Python execution and tests use the scTidy environment; R was used only for the authorized synthetic reference generation.

The comparison checked:

- fitted values on the same prediction grid;
- Bayesian pointwise uncertainty;
- total effective degrees of freedom;
- residual scale;
- smoothing parameter after penalty-scale conversion;
- REML objective;
- convergence status.

The predeclared expanded matrix contained 36 cases:

- random seeds 7, 42 and 101;
- regular, repeated and uneven pseudotime values;
- `x` scales of `1e-3` and `1e3`;
- `y` scales of `1e-3` and `1e3`;
- independent group-A and group-B trends;
- insufficient unique `x`;
- constant `x`;
- constant `y`.

Result: **36/36 passed**.

For the 27 valid fits, the largest observed discrepancies were:

| Quantity | Maximum discrepancy |
|---|---:|
| normalized fitted value | `3.91e-8` |
| normalized uncertainty | `2.18e-8` |
| absolute EDF | `2.99e-6` |
| relative scale | `1.53e-8` |
| relative smoothing parameter | `4.61e-6` |
| absolute REML objective | `1.23e-9` |

The fixed acceptance limits were `1e-5` for normalized predictions/uncertainty, `1e-4` for EDF/scale/REML, and `1e-3` for the smoothing parameter.

The original-R reference fixtures are retained at:

```text
tests/data/gam_cs_r_reference.json
```

Routine tests use these frozen outputs without requiring an R installation. The production-import verification and plotting tests are in:

```text
tests/_r/test_gam_cs.py
tests/trajectory/test_monocle2_plotting.py
```

The recorded focused regression result from the integration run is 43 passed and 10 subtests passed. The example also performs actual plot rendering. Counts are historical scoped evidence, not a guarantee about future versions or a whole-project test result.

## Reproduce or inspect the evidence

From a source checkout with the plotting requirements and pytest installed:

```sh
MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m pytest -q \
  -p no:cacheprovider tests/_r/test_gam_cs.py tests/trajectory/test_monocle2_plotting.py
```

This checks frozen **original R outputs**, basis/input guards, group alignment and real draw/save. It does not generate new R evidence.

To repeat the 36-case original-R comparison, install the reference `mgcv` version in an R library independently of the Python runtime, then run:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B internal/docs-history/docs/validation/gam/reproduce.py \
  --output /path/to/new-empty-validation-directory \
  --rscript /path/to/Rscript --r-library /path/to/existing-R-library
```

The `docs/validation/` records are not part of the distributed source tree; the validation scripts were moved to the repository-local archive `internal/docs-history/docs/validation/gam/` in version unification U1 (2026-11-26). They resolve the repository root and `reference.R` relative to their original location, so run them from a restored `docs/validation/gam/` copy. The script does not install packages, accepts only an empty output directory and exits nonzero on a failing comparison. Outputs include inputs, original R predictions/summary/session information and a per-case comparison with Python package versions. `reference.R` is a small reference driver, not a distributed copy of mgcv. Ordinary Python fitting does not require R. Group-A and group-B cases are independent fits, not a joint grouped model; group-A duplicates the regular generator and is not an additional independent simulation design. The matrix is a bounded regression suite, not an exhaustive/randomized statistical validation study.

Integration evidence (`docs/validation/gam/expanded-comparison.json`) and the fixed contract (`docs/validation/gam/ACCEPTANCE.md`) are kept with the validation records, which are not distributed. That JSON is a copied historical run artifact, not a fresh run on the reader's system. Re-running may expose platform/version differences; report failures rather than adjusting the limits after inspecting them.

The portable reproduction driver was also actually executed when preparing this page: **36/36 passed**, using the same authorized original-R reference environment. Its fresh package versions and per-case metrics are retained in `docs/validation/gam/reproduction-result.json` (validation records, not distributed). Only the backend path in that public report was normalized to the repository-relative `_r/gam_cs.py`; metric values were not changed. The R session readback of that run confirmed R 4.5.3, mgcv 1.9-5 and OpenBLAS 0.3.33/LAPACK 3.12.0; the frozen test references have since been refit, now with R 4.6.2 / mgcv 1.9-5. This strengthens reproducibility of this contract, not support for excluded models.

## Scientific interpretation for single-cell and spatial workflows

The implementation can be used when the response is a continuous expression-like value and the analysis intentionally specifies the Gaussian trend model above. The origin of the rows may be single-cell or spatial transcriptomic data; the numerical backend receives only the supplied response, pseudotime/continuous coordinate, and grouping labels.

This does not make a Gaussian model appropriate for every expression matrix. Raw counts, overdispersed counts, zero inflation, spatial count likelihoods and observation-level heteroscedasticity require a separate statistical decision. The backend does not infer pseudotime, normalize expression, select a family, or decide whether cells or spots are biological replicates.

For cell-level trends, users should also decide whether the intended inferential unit is a cell, sample, patient or another replicate level. This replacement claim concerns numerical fitting parity, not biological-replicate validity.

## Explicit non-claims

The following are outside the accepted replacement contract and must not be described as verified parity:

- non-Gaussian families or links;
- negative-binomial GAMs;
- observation weights;
- multiple smooth terms;
- `by` smooth terms in the mgcv sense;
- joint grouped/factor-smooth models;
- random effects;
- arbitrary `k`;
- user-supplied knots;
- complete weighted/NA semantics;
- all extrapolation or uncertainty options;
- pixel-identical R layout, colors, legends or theme rendering;
- real single-cell or spatial datasets;
- whole-project wheel release readiness;
- formal legal clearance for the mixed-license distribution.

The current implementation supports independent Python-side State fits for the plotting wrapper. That is not equivalent to a general mgcv factor-smooth or joint grouped model.

## Reproducibility and numerical boundary

The frozen numerical references are version- and backend-scoped:

- R 4.6.2 (`Rscript --vanilla`, OpenBLAS 0.3.34);
- `mgcv` 1.9-5;
- Python 3.12 in the designated scTidy development environment;
- SciPy/BLAS/LAPACK versions used by that environment.

The original 36-case acceptance run used R 4.5.3, `mgcv` 1.9-5 and, for a historical diagnostic, `mssm==1.2.5`.

The `cs` penalty assigns unequal shrinkage to two near-null directions. Last-bit changes in knots or curvature matrices can rotate those directions. Reference fixtures therefore preserve original binary floating-point inputs; when CSV fixtures are read, use `float_precision="round_trip"`. Cross-platform bitwise identity is not claimed, although the tested numerical tolerances are tight. A broader diagnostic found near-machine-precision agreement for the smoothCon design basis over k=5–25, but unresolved penalty eigenspace/REML discrepancies for some k and x distributions; see the GAM section of [VALIDATION.md](VALIDATION.md#gam-scope).

## License and dependency notice

The adapter and its provenance notice are under the explicit GAM license boundary:

```text
licenses/gam/COPYING
licenses/gam/NOTICE.md
```

`mssm==1.2.5` was present in that comparison environment only for a historical diagnostic; it is not a scTidy dependency (the optional pin was removed in version unification U1) and is not vendored. The repository contains mixed-license components and does not make a blanket permissive-license claim. A local wheel contents smoke test passed, but no release publication or formal legal review has been completed.

## Suggested GitHub wording

> scTidy includes a scoped native replacement for the Gaussian `mgcv::gam()` trend model used by its Monocle2 plotting workflow: one univariate `s(x, bs="cs", k=10)` term, Gaussian identity link, unweighted observations and REML. Against original R/mgcv synthetic references, the implementation passed 36/36 predeclared cases covering repeated/uneven inputs, scale changes, independent groups and degenerate inputs (original run: R 4.5.3/mgcv 1.9-5; the frozen test references are R 4.6.2/mgcv 1.9-5 refits). This is not a claim of full `mgcv` replacement, negative-binomial or weighted GAM support, pixel-identical R plotting, or real-data validation. See `docs/ALGORITHMIC_REPLACEMENT_GAM.md` for the contract, metrics, fixtures and limitations.
