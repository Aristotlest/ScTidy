# Maintainer decisions on SPEC.md §5 (2026-11-23)

Decided by the maintainer from the spec text and black-box behaviour. No SoupX source code or old scTidy port was consulted.

General rules:
- Blocking scTidy tests (SPEC §3.1) take precedence.
- Where the tests are silent, follow the SoupX help-page prose, then the paper.
- Every deliberate deviation from the help text or paper is recorded in docs (AMBIENT_RNA.md) and asserted in a test.

| # | Decision |
|---|---|
| 1 | Lexical capture order; extra counters columns as in SPEC. Accepted. |
| 2 | Unknown `called_cells` barcodes raise `ValueError`. Accepted. |
| 3 | Row fingerprint canonical form as in SPEC §2.1. Accepted. |
| 4 | Duplicate genes within a set raise an error. Manual estimates carry `status='estimated'`, `supported=True`. Accepted. |
| 5 | `'estimated'` is the success label. `insufficient_clusters` applies when there are fewer than 2 clusters. Accepted. |
| 6 | `min_expected` passes with `>=`. `low_support` = 10 only if a blocking test requires that constant; otherwise expose it as a documented module constant. Reason precedence as in SPEC. |
| 7 | Canonical sorting and summation order as in SPEC. Accepted. |
| 8 | Keep the mode parametrisation of the prior (scTidy contract/tests). Document that the SoupX help text and paper describe `priorRho` as the prior mean, and add a test pinning the mode semantics. |
| 9 | Mode search in `[0, rho_max]` with a 1001-point grid plus bounded refinement. Interval is the equal-tailed interval of the truncated mixture. Accepted. Document the difference from R's summary. |
| 10 | Follow the help text ("at or above"): use `>=` for both the soup-quantile and `tfidf_min` filters, UNLESS a blocking test encodes strict `>`. In that case keep `>` and document it. |
| 11 | Keep own-marker-cluster exclusion as an extra safeguard, documented as a deviation. |
| 12 | Full-removal tolerance and memory formula as in SPEC. Accepted. |
| 13 | Rounding RNG draw order and `seed=0` default as in SPEC. Accepted. |
| 14 | A contamination dict whose `'profile'` differs from the passed profile raises an error. Accepted. |
| 15 | Only `correct_ambient_counts` warns for rho > 0.5. Accepted. |

R oracle: SoupX from CRAN is installed into the isolated library `<cleanroom>/rlib`, used with the project Rscript. No conda env was modified. Operators may call only exported SoupX functions, black-box.

## Revisions after stage-2 report (maintainer, 2026-11-23)
- #10 revised: follow R and the help text exactly.
  - tf-idf filter: strict `>`. The help says "greater than" and the black-box R probe confirms it.
  - Soup-quantile filter: `>=`. The help says "at or above" and the R probe includes ties.
  - The blocking scTidy test that encodes strict `>` for the soup quantile was written against the old GPL-2 port, so update it at integration to assert R's tie behaviour. Note this in the docs.
- #8 wording: the SoupX help itself says `priorRho` is the prior mode. Only the paper and vignette say mean. Keep the mode semantics and fix the doc note accordingly.
- maxMarkers: R used 120 markers with maxMarkers=100 under relaxed filters. At integration, characterise this black-box (vary maxMarkers and the filters, record R's marker count). Match R if a simple rule explains it; otherwise document the cap as a deviation.
- The public PBMC 10k v3 data is user-authorised ("choose commonly used public data for the real-data comparison"). Run it in the public-data benchmark batch.
