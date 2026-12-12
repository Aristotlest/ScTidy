# PROVENANCE: stage-1 specification of the glmnet binomial path driver and CV

- Date: 2026-12-05. All tool calls were made between 12:19 and 12:50 UTC.
- Author: the stage-1 specification-writer agent (Claude Code subagent). The runtime system prompt identifies the model as `claude-opus-5-5`.
  - The agent had no request-level audit inside the session. Provider, upstream host and request/session IDs were therefore not visible to it.
- Deliverables (all in this directory, `<cleanroom>/glmnet_driver/spec/`):
  - `SPEC_DRIVER.md`
  - `PROVENANCE.md` (this file)
  - `probes/` (scripts, rendered sources, raw outputs, and a verbatim command log)

## 1. Isolation statement

The author did **not** open, print, grep, diff, list the contents of, or summarise any of the following:

- glmnet source code of any kind:
  - the installed package's `R/`, `libs/` and `mortran/` directories (their **names** appeared once in a top-level `ls` of the installed package directory, §3; their contents were never listed or opened);
  - `src/`, source tarballs, GitHub or CRAN source pages;
  - any Fortran, C++ or R code of glmnet.
- The `.R` code-chunk files, and also the `.Rmd` files, in the package `doc/` directory. Their **names** appeared in the same `ls` (§3); none was opened.
- Function bodies in R:
  - No function name was typed without parentheses.
  - No use of `body()`, `deparse()`, `getAnywhere()`, `:::`, environment or namespace inspection, `trace()`, `debug()`, `browser()` or `edit()`.
  - `trace.it` was never used.
  - Only these exported functions were called: `glmnet`, `cv.glmnet`, `coef`, `predict`, `deviance`, `glmnet.control` and `assess.glmnet`. In addition, `tools::Rd_db`, `tools::Rd2txt`, `packageVersion` and `jsonlite::toJSON` were used.
  - Only returned objects were inspected: list components such as `lambda`, `a0`, `beta`, `dev.ratio`, `nulldev`, `npasses`, `df`, `jerr`, `cvm`, `cvsd`, `index` and `fit.preval`, plus warning and error messages.
- Anything under `<scTidy>` except the read-first files listed in §2. In particular:
  - no file named `_r/glmnet_binomial.py` (anywhere);
  - no scTidy tests;
  - nothing in `benchmarks/glmnet_binomial/` or `tests/fixtures/glmnet_binomial/`;
  - neither `docs/REGULON_RESPONSE_AND_ENET.md` nor `regulon/elastic_net.py`;
  - nothing in `<project>/{backups,validation,evidence,staging}`.
  - The allowed file `scTidy/docs/cleanroom/glmnet/PROVENANCE.md` *mentions* some of these names (for example `_r/glmnet_binomial.py` and test file names). Reading it did not open those files.

Every file this stage created is inside `spec/`. Nothing outside `spec/` was modified. No package was installed. BLAS and OpenMP were limited to 1 thread for every R and Python run (`run_r.sh` exports `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`; Python runs set the same, plus `NUMBA_NUM_THREADS=1` for the solver).

## 2. Files read (allowed)

| file | how |
|---|---|
| `<cleanroom>/glmnet_driver/INTERFACE.md` | full read (twice) |
| `<scTidy>/sctidy/_r/glmnet_irls.py` | full read; later `sed -n 40,145p` and `145,270p` re-reads |
| `<scTidy>/docs/cleanroom/glmnet/SPEC.md` | full read; later a `grep` for max_irls/pmin |
| `<scTidy>/docs/cleanroom/glmnet/DECISIONS.md` | full read; later a `grep` and `sed -n 1,40p` |
| `<scTidy>/docs/cleanroom/glmnet/PROVENANCE.md` | full read |
| directory listings | `cleanroom/glmnet_driver/`, `cleanroom/glmnet_driver/spec/`, `scTidy/docs/cleanroom/glmnet/` |

## 3. glmnet documentation sources (allowed sources 1 and 2)

- Environment:
  - R: `<R-4.6.2-env>/bin/Rscript --vanilla` with `LC_ALL=C`.
  - Versions: R 4.6.2 (2026-10-29) and glmnet 5.2, as printed by `probes/render_help.out` and `probes/out/P17_control_defaults.log`.
- Installed package directory: `<R-4.6.2-env>/lib/R/library/glmnet/`. One `ls` of this directory and of its `doc/` subdirectory showed only names:
  - top level: `CITATION DESCRIPTION INDEX Meta NAMESPACE NEWS.md R README.md data doc help html libs mortran`;
  - `doc/`: `Coxnet.{R,Rmd,pdf}`, `coxdev.{R,Rmd,html}`, `glmnet-history.{R,Rmd,pdf}`, `glmnet.{R,Rmd,pdf}`, `glmnetFamily.{R,Rmd,pdf}`, `index.html`, `relax.{R,Rmd,pdf}`.
- **Help pages.** `tools::Rd_db("glmnet")` was rendered with `tools::Rd2txt` into `probes/help/*.txt` by `probes/render_help.R` and `probes/render_help2.R`.
  - Rendered: glmnet, glmnet.control, cv.glmnet, predict.glmnet, predict.cv.glmnet, deviance.glmnet, glmnet.fit, print.glmnet, plot.cv.glmnet, glmnet-package, assess.glmnet, glmnet.measures, glmnet.path, get_start, weighted_mean_sd, dev_function, elnet.fit, glmnet-internal, obj_function, pen_function, get_eta, predict.glmnetfit, print.cv.glmnet, bigGlm, BinomialExample.
  - Read in full or in part: glmnet, glmnet.control, cv.glmnet, predict.glmnet, predict.cv.glmnet, deviance.glmnet, assess.glmnet, glmnet.measures, glmnet.path, get_start, weighted_mean_sd, dev_function, glmnet.fit.
  - Rendered but not read beyond a line count: the rest.
- **Vignette prose.** `pdftotext` was not installed (`which pdftotext` returned nothing), so the PDFs were converted with Ghostscript: `.../env/bin/gs -q -dNOPAUSE -dBATCH -sDEVICE=txtwrite`.
  - Converted: `doc/glmnet.pdf`, `doc/glmnetFamily.pdf`, `doc/glmnet-history.pdf` and `doc/relax.pdf`, giving `probes/vignettes/*.txt`. They were then normalised with `tr`/`sed` into `*.clean.txt`.
  - Read, in part: `glmnet.clean.txt` only, by grep for keywords and by line ranges 30–60, 176–200, 236–275, 258–267, 290–312, 420–500, 680–760, 960–1060, 1438–1540 and 1488–1502. The vignette code chunks visible in the PDF text were treated as prose, and no code was derived from them.
  - `glmnetFamily`, `glmnet-history` and `relax`: converted and line-counted, but not read.
- **NEWS.md and README.md** were copied into `probes/vignettes/`. `NEWS.md` was read (lines 1–140, a grep of lines 140–390, and later lines 1–30 and 138–147 plus a grep). `README.md` was not read.
- **Papers (allowed source 3).** Two fetches were attempted and both failed:
  - `WebFetch https://www.jstatsoft.org/article/view/v033i01` failed with "Unable to verify if domain www.jstatsoft.org is safe to fetch ... network restrictions".
  - `WebFetch https://pmc.ncbi.nlm.nih.gov/articles/PMC2929880/` failed the same way.
  - `timeout 15 curl -sS -o /dev/null -w '%{http_code}' https://www.jstatsoft.org/article/view/v033i01` returned no HTTP status.
  - The paper was therefore not read. No rule depends on it (SPEC Q9). Tibshirani et al. (2012) was not fetched.

## 4. Black-box probes (allowed source 4)

R probes were run with `bash probes/run_r.sh <probe>.R`. That script runs `LC_ALL=C OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .../Rscript --vanilla` and writes the log to `probes/out/<probe>.log`. JSON dumps are written with `jsonlite::toJSON(digits = I(17), matrix = "columnmajor")`.

Analysis scripts were run with `<sctidy-env>/bin/python -B` and their output saved as `probes/out/*.out`.

| probe | script(s) | purpose | raw output |
|---|---|---|---|
| helpers | `common.R`, `common_py.py`, `kwmap.py`, `run_r.sh` | data generator, JSON dump, loaders, R-arg → interface mapping | — |
| P02 | `P02_lambdamax.R`, `P02_analyse.py`, `P02b_analyse.py`, `P02c_analyse.py` | standardisation, penalty rescaling, lambda_max, constant columns, first-lambda solution, nulldev | `P02.json`, `P02_lambdamax.log`, `P02*_analyse.out` |
| P03 | `P03_lambdaseq.R`, `P03_analyse.py` | flmin default/floor, lambda sequence arithmetic, reported first lambda | `P03.json`, `.log`, `.out` |
| P04 | `P04_earlystop.R`, `P04_analyse.py`, `P04_analyse2.py` | early-stopping rule (164 control settings) | `P04.json`, `.log`, `.out` |
| P05 | `P05_userlambda.R`, `P05_analyse.py` | user lambda, short paths, nlambda 1/2/3, first a0 | `P05.json`, `.log`, `.out` |
| P06 | `P06_devscale_misc.R`, `P06_analyse.py` | deviance scale, zero weights, tiny-variance columns, maxit exhaustion | `P06.json`, `.log`, `.out` |
| P08 | `P08_interp.R`, `P08_analyse.py` | `coef`/`predict` interpolation in lambda | `P08.json`, `.log`, `.out` |
| P09 | `P09_cv.R`, `P09_analyse.py` | cv.glmnet rebuilt from plain per-fold glmnet fits; clip bound; grouped/ungrouped; lambda.min/1se | `P09.json`, `.log`, `.out` |
| P10 | `P10_cv_extra.R` | assess.glmnet clip bound, ties, fit.preval scale, N/K = 3 boundary, nfolds < 3, weight scaling | `P10.json`, `P10_cv_extra.log` |
| P11 | `P11_errors.R` | input validation messages | `P11_errors.log` |
| P12 | `P12_reference.R`, `P12_compare.py` | end-to-end reference scenarios S1–S13 and C1–C7 at thresh 1e-7 and 1e-14; prototype comparison | `P12.json`, `P12_reference.log`, `P12_compare_tf0.5.out`, `P12_compare_tf0.5_final.out` (identical) |
| P13 | `P13_limits_stop.R`, `P13b_limits_stop.R`, `P13c_limits_devmax.R` | zero limits disable the fdev rule only | `P13.json`, `.log` files |
| P14 | `P14_noint_tol.py` | intercept = FALSE tolerance-scale experiments (prototype only) | `P14_noint_tol.out` |
| P15 | `P15_compare_edges.py` | prototype vs R on the P02/P03/P05/P06 fits | `P15_compare_edges.out` |
| P16 | `P16_budget.py` | D5 per-lambda budget vs cumulative budget, against R | `P16_budget.out` |
| P17 | `P17_control_defaults.R` | `glmnet.control()` return value (factory defaults) | `P17_control_defaults.log` |
| P18 | `P18_pf_inf.R`, `P18_compare.py` | penalty.factor = Inf vs exclude vs dropped column | `P18.json`, `P18_pf_inf.log`, `P18_compare.out` |
| P19 | `P19_maxit_small.R` | total pass budgets 1–8 | `P19.json`, `P19_maxit_small.log` |

- There are no probes numbered P01 or P07. Those numbers were never used.
- `probes/proto_driver.py` is a **spec-validation prototype** written by this author from the rules in SPEC_DRIVER.md, to measure them against R. It is not the stage-2 deliverable.
  - It loads the existing clean-room solver `scTidy/sctidy/_r/glmnet_irls.py` by file path with `importlib`, so no other scTidy module is imported.
  - It was edited during the work. The changes were: the zero-limit fdev rule, scalar user lambda, the experimental `budget=` switch for P16, and the pf = Inf rule.
  - Its final state is the one used for the `_final` comparison outputs and for P18.

## 5. Every command run

`probes/command_log.md` reproduces, verbatim and in order, every tool call this agent made, with timestamps. It lists 118 calls: 113 `Bash`, 1 `ToolSearch`, 2 `WebFetch` and 2 `Write`.

The session transcript records a call only after it completes, so the last three `Bash` calls are not in the log. They touched only `spec/PROVENANCE.md` and `spec/probes/command_log.md`:

1. A Python edit of this section, followed by a regeneration of `command_log.md` and `git status --short | wc -l` in scTidy (output `0`).
2. `grep -n "^### \[11[5-8]\]" command_log.md; tail -c 300 command_log.md`, a read-only check of the log.
3. A Python edit of this paragraph.

The listed calls comprise:

- 1 `ToolSearch`
- 2 `WebFetch` (both blocked)
- every `Bash` command, with heredoc script bodies in full
- the file-creation calls for `SPEC_DRIVER.md` and `PROVENANCE.md` (path only)

The log was extracted from the agent's own session transcript. No other tools (no Read/Grep/Glob tools, no sub-agents) were used.

## 6. Notes on interpretation

- "Observed" in the spec means a probe measured the value.
- Rules marked as inferred are the simplest consistent explanation. The probe that tested each one is named.
- Where help text and observation disagree, the spec follows the observation and records the disagreement. Examples:
  - `pmin`: 1e-5 in the vignette, 1e-9 in `glmnet.control()`.
  - `nulldev`: "per observation" in the help, a weighted sum in practice.
