# PROVENANCE: clean-room implementer log (stage 2)

Date: 2026-11-23. Implementer: stage-2 clean-room implementer.
Deliverable: `<cleanroom>/soupx/impl/sc_ambient_rna.py` (GPL-3.0-or-later),
written from scratch from `../SPEC.md` and `../DECISIONS.md` (decisions override the spec).

## 1. What was read

| Path / source | How | Purpose |
|---|---|---|
| `<cleanroom>/soupx/SPEC.md`, `DECISIONS.md` | full | method specification and decisions |
| `tests/qc/test_sc_ambient_rna.py`, `tests/qc/test_ambient_rna_auto.py` | full | black-box contract |
| `examples/ambient_rna_correction.py`, `examples/ambient_rna_auto.py` | full | black-box contract |
| `sctidy/__init__.py`, `sctidy/core/_api_utils.py` | full | package conventions (lazy import; so a stub package can be used) |
| `sctidy/core/tidy_object.py` | grep of `def`/`class`/`adata` lines only | how a ScTidyObject exposes its AnnData (`.adata`) |
| `ls sctidy` | file names only | layout |
| SoupX 1.6.2 help pages via `tools::Rd_db('SoupX')` + `tools::Rd2txt` | prose/Usage/Arguments/Details/Examples of `SoupChannel`, `estimateSoup`, `setSoupProfile`, `calculateContaminationFraction`, `adjustCounts`, `setClusters`, `setContaminationFraction`, `autoEstCont`, `quickMarkers`; plus `ls('package:SoupX')` | exported call signatures and argument semantics for the oracle |

Isolation statement. No SoupX source was opened, printed, deparsed or grepped (no GitHub/CRAN
code, no `body()`/`deparse()`/`getAnywhere()`, no file under the installed package directory
`<cleanroom>/rlib/SoupX`; help was read only through the Rd database renderer).
No `qc/ambient_rna.py` other than my own (in `sctidy/`, the temporary scTidy snapshot,
validation backups or build dirs), no `licenses/soupx/*` and no
`docs/AMBIENT_RNA.md` was opened or diffed. One early command (`grep -rln ScTidyObject
sctidy/*.py`, which would have scanned all package files including the forbidden one) was
**blocked by the permission system before execution** and produced no output; it was replaced by
the targeted read of `core/tidy_object.py` above. The test harness registers a stub `sctidy`
package so the real scTidy package and its ambient module are never imported. Nothing under
the scTidy checkout was modified; no packages were installed; the local validation directory was not
read (the optional PBMC 10k data were not used).

## 2. What was run

Python: `python -B` (numpy 2.2.6, scipy 1.15.2, pandas 2.3.1,
anndata 0.12.0, pytest 9.2.0) with `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg`.
R: `Rscript --vanilla`, `LC_ALL=C`, library path
`<cleanroom>/rlib` first; R 4.5.3, SoupX 1.6.2 (pre-U1 run; the SoupX oracle now runs
on the baseline legacy env, R 4.4.3 with SoupX 1.6.2). Exported functions only.

1. Contract tests (verbatim copies, sha256 identical to the scTidy originals; only
   `tests/conftest.py` redirects `sctidy.qc.ambient_rna` to this module):
   `python -B -m pytest -p no:cacheprovider tests/qc/test_sc_ambient_rna.py tests/qc/test_ambient_rna_auto.py -q`
2. Examples (unmodified, executed from `examples/` via `tests/run_examples.py`).
3. Deviation + SPEC §3.3 property tests: `tests/test_deviations_properties.py`.
4. Black-box oracle: `test_r_blackbox.py` (fixtures `oracle/fixtures.py`, R driver
   `oracle/soupx_oracle.R`, tie probe `oracle/probe_ties.R`); results in `oracle/work/report.json`.

Results: see section 4 (filled from the final run).

## 3. Deviations from SPEC and why

| # | Item | SPEC | Implemented | Reason |
|---|---|---|---|---|
| 1 | tf-idf filter | `tfidf > tfidf_min` | `tfidf >= tfidf_min` | DECISIONS 10 (no blocking test encodes strict). **See open issue A.** |
| 2 | soup-quantile filter | strict `>` | strict `>` | DECISIONS 10 exception: blocking test `soup_quantile=1 -> no_markers` encodes strict. |
| 3 | `low_support` constant | fixed 10 | module constant `LOW_SUPPORT_EVIDENCE = 10` | DECISIONS 6 (no blocking test reads it). |
| 4 | `counters.n_excluded_called` | unspecified meaning | in-range droplets of the capture excluded because they are in `called_cells` | DESIGN choice inside SPEC latitude. |
| 5 | `capture_diagnostics` | 4 columns | additionally `unrounded_removed` | makes `target = unrounded_removed + unallocated` checkable. |
| 6 | posterior interval | equal-tailed truncated mixture | same; if the in-range posterior mass underflows to 0, `low = high = mode` | numerical guard only (not reachable in the tests/oracle). |
| 7 | profile dict validation | profile table + raw membership | also requires `params['genes']` (if present) to equal the profile index order | fingerprints are defined on the raw gene order. |
| 8 | contamination dict | supported/status/finite | `supported` must be a bool `True`, `status == 'estimated'`; missing columns are treated as supported/estimated (manual results carry both anyway) | uniform consumption of both estimators. |

Unchanged from SPEC: mode parametrisation of the prior (DECISIONS 8), mode search on
`[0, rho_max]` with 1001 probes + bounded refinement and boundary-exact rule (DECISIONS 9),
own-marker-cluster exclusion (DECISIONS 11), full-removal tolerance `1e-9` and memory formulas
(DECISIONS 12), rounding with a local `default_rng(seed)` in CSR order (DECISIONS 13), profile
equality requirement (DECISIONS 14), only `correct_ambient_counts` warns for rho > 0.5
(DECISIONS 15).

## 4. Results (final module sha256 d5f08c25...b956)

Local:
- scTidy contract tests (verbatim copies): **70 passed**, 1 warning (scipy
  `SparseEfficiencyWarning` raised by the test's own `a.X[4,0]=0` assignment).
- `tests/test_deviations_properties.py`: **39 passed** (DECISIONS 6/8/9/10/11/13 asserted;
  SPEC 3.3 properties for 6 random cases x cell/cluster mode; `_alloc` properties x 20; BH).
- Both scTidy examples run unmodified (auto example rho = 0.0864, truth 0.1, |diff| < 0.04).
- No contract test was found to contradict the SPEC.

Black-box oracle (`test_r_blackbox.py`; full run with 200 seeds: 14 passed, 2 skipped = O5/O6 on
single-cluster R1; asserted-deviation test passed separately; final re-run without rounding:
13 passed, 5 skipped). R1 = scTidy fixture A; R2 = seeded synthetic (2 captures x 5000 empties
with 1-50 UMI + 600 cells, 6 clusters x 20 private markers, 2000 genes, true rho 0.05/0.15).

| ID | Criterion | R1 | R2 |
|---|---|---|---|
| O1 profile | max abs <= 1e-12 | 3.3e-16 | 2.5e-16 |
| O2 manual rho | rel <= 1e-6 | 4.7e-11 | 1.9e-11 (py 0.047486/0.151527 vs R same) |
| O3 cell subtraction (per-cell rho) | entry and cell-total <= 1e-3 | 0 / 0 | 1.7e-13 / 1.1e-12 (0 edge cells excluded) |
| O4 cluster subtraction | as O3 | 0 / 0 | 9.1e-13 / 7.3e-12 |
| O5 tf-idf / q (241 shared pairs) | <= 1e-10 | n/a | 4.9e-15 / 2.2e-17 |
| O6 auto rho (defaults) | both within 0.035 of truth; abs(py-R) <= 0.02 | n/a | cap0: py 0.04376, R 0.043, truth 0.05; cap1: py 0.12015, R 0.123, truth 0.15 |
| O7 rounding, 200 seeds | integers, 0<=x<=n; <=1% entries beyond 3 SE; total within 3 SE | vacuous (all removals integral) | py: 0.35% entries z>3, total z 1.15; R: 0.34%, total z 0.53 |

Asserted deviations vs R (black-box, R2/cap0):
- DECISIONS 9: R reports rho on a 0.001 grid within [0.01, 0.8] (0.043); this module returns
  exact 0 when the posterior mode is at 0.
- DECISIONS 10 tie probe (`oracle/probe_ties.R`): R **excludes** a marker when
  `tfidfMin == tfidf` (included at `tfidf - 1e-12`), i.e. strict `>`; R **includes** a gene whose
  soup est equals the type-7 soup quantile (and still includes it at `q + 1e-9`, so R's quantile
  rule is not exactly a type-7 comparison over all genes). This module does the opposite in both
  ties (`>=` tf-idf per DECISIONS 10; strict soup quantile per blocking test).

## 5. Open issues for the maintainer

A. DECISIONS 10 premise: the help text "at or above" belongs to `soupQuantile`; for `tfidfMin`
   the autoEstCont Details say "tf-idf value greater than tfidfMin", and the black-box probe
   confirms strict `>` in R. The SPEC's original strict rule therefore matches both R and help.
   Implemented `>=` as decided; switching is a one-character change in `_auto_capture`
   (`tfidf[k, g] >= opts['tfidf_min']`) plus the asserted test.
B. DECISIONS 8 premise: the autoEstCont help Arguments describe `priorRho` as the "Mode of gamma
   distribution prior" (only the paper/vignette say mean). The implementation (mode) agrees
   with the help; the planned doc note should say that the paper/vignette, not the help, differ.
C. `maxMarkers`: with `tfidfMin=0.5, soupQuantile=0.5` R used 120 markers on R2/cap0 although
   `maxMarkers` defaults to 100; this module caps at `max_markers` (100) by rank. Not explored
   further (would need more black-box probing); O6 is unaffected (79 and 23 markers selected).
D. Optional PBMC 10k v3 real-data oracle was not run (project rule: real data needs explicit
   user authorisation; scope kept to synthetic fixtures).
E. Auto estimates on R2 are biased low for both implementations (cap1: py 0.120, R 0.123,
   truth 0.15), consistent with marker/soup-quantile selection effects; within the SPEC 0.035.

## Integration into scTidy (2026-11-24, integrator)

- Module copied to `sctidy/qc/ambient_rna.py`; changes: docstring paths, the
  deviation list, and the tf-idf filter switched from `>=` to strict `>`
  (revised DECISIONS #10; black-box R drops a tf-idf tie).
- Soup-quantile tie re-probed directly with the scTidy contract fixture (soup
  fractions `.001`x4, `.996`, `0`): SoupX 1.6.2 returns "no plausible marker
  genes" for `soupQuantile` .2/.5/.8 (quantile exactly `.001`) and fits at .19.
  R therefore drops a gene whose soup fraction equals the quantile; the strict
  filter and the unchanged blocking test are kept, overriding the `>=` revision.
  The R2 inclusion in section 4 above concerned a gene that was also a tf-idf
  marker of other clusters. Asserted by `test_soup_quantile_filter_strict_like_r`.
- maxMarkers (open issue C): R's `markersUsed` lists every gene with
  tf-idf > `tfidfMin` regardless of `maxMarkers`/`soupQuantile` (120 on R2/cap0);
  R's rho changes with `maxMarkers`, and the implemented rank cap of the
  quantile-filtered set reproduces it within 0.0012 for `maxMarkers` in
  {5,20,100,1000} x `soupQuantile` in {0,.9}. Asserted by `test_max_markers_rule`.
- The old port was removed by replacing the whole file; its body was not read.
  `licenses/soupx/` was moved out of the repository (its R files were not opened).
