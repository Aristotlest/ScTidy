# R 4.6.2 `stats::nlminb` (PORT) port

`sctidy/_r_nlminb.py` is a literal Python port of R's bounded `nlminb`, written to
reproduce R 4.6.2 bit for bit (same floating-point operation order, convergence
tests, messages, iteration and evaluation counts). It is called only by the private
glmGamPoi overdispersion port `sctidy/_glmgampoi_overdisp.py`. No R runtime is used.

Ported sources (R 4.6.2, read-only copies from the R subversion tag
`https://svn.r-project.org/R/tags/R-4-6-2/`, batch 10c, 2026-11-29):

| File in R | md5 | Ported parts |
|---|---|---|
| `src/library/stats/R/nlminb.R` | `33ff50c0772ba9684778a3711303750d` | `nlminb()` driver: defaults, `control` handling, `port_cpos` messages, bounds |
| `src/library/stats/src/port.c` | `e3c351e623b2eac5cd35e9192ecea554` | `port_ivset`/`Rf_divset`, `port_nlminb`, `nlminb_iterate`, C replacements of PORT utilities |
| `src/library/stats/src/port.h` | `f76790dd1e806465ea83956b8540188b` | IV/V subscripts |
| `src/library/stats/src/portsrc.f` | `39a24c3b1f70ce853bcc67677ecde815` | `DRMNHB` (bounded, Hessian) and `DRMNGB` (bounded, gradient only) with the routines they call (`DA7SST`, `DG7QSB`, `DG7QTS`, `DS7BQN`, `DD7DGB`, `DD7DOG`, `DL7*`, `DS7IPR`, `DS7LVM`, `DQ7RSH`, `DV7*`, `DV2*`, `DR7MDC`, `DPARCK`, `DV7DFL`, ...) |
| `src/nmath/{lgamma,lgammacor,gamma,polygamma,stirlerr,chebyshev,cospi,d1mach,i1mach}.c` | (R 4.6.2 tag) | `lgammafn`, `digamma`/`trigamma` (`dpsifn`) as called by glmGamPoi's compiled code (in `_kernels/glmgampoi_overdisp.py`) |

Licence: R and these files are distributed under the GNU General Public License,
version 2 or (at your option) any later version (file headers: "Copyright (C)
1995-2012 / 2005-2026 The R Core Team"). The PORT routines in `portsrc.f` were
written by David M. Gay (Bell Laboratories; netlib PORT library, "CODED BY DAVID M.
GAY") and are distributed with R under R's licence; the copy used carries no separate
licence statement. scTidy is GPL-3, compatible with GPL (>= 2). This notice is not a
legal opinion.

Other R arithmetic reproduced (rules re-implemented from the installed sources, no code
copied): matrixStats 1.5.0 (`Artistic-2.0`) `rowMeans2`/`colMeans2`/`rowVars` with
`refine = TRUE` and base R `mean`/`rowMeans` long-double accumulation, used by the
glmGamPoi `glm_gp(~ 1, offset)` path in `_kernels/glmgampoi_overdisp.py`.

Validation: `tests/_kernels/test_glmgampoi_overdisp_exact.py` (27 `nlminb` cases against live
R 4.6.2, bitwise).

## Other R base/stats ports

The following private modules reproduce further R base/stats code paths. They were
consolidated into this notice on 2026-11-30; the R sources quoted were checked in the
R 4.6.2 source tree (`R-4.6.2.tar.gz`).

| scTidy module | R sources (R 4.6.2 unless stated) | Upstream credits in the file headers |
| --- | --- | --- |
| `_r/random.py` | `src/main/RNG.c`, `random.c`, `sort.c` (`set.seed`, Mersenne-Twister/Inversion/Rejection, `sample`/`sample.int`, `do_sample2`, `ProbSampleReplace`/`ProbSampleNoReplace`, `revsort`) | The R Core Team, R Foundation, R. Gentleman and R. Ihaka; MT19937 by Makoto Matsumoto and Takuji Nishimura (1997, 1999), as distributed with R |
| `_r/hclust.py` | `src/library/stats/src/distance.c`, `hclust.f` (incl. `hcass2`), `R/hclust.R`, `cutree` (validated against R 4.4) | `hclust.f`: F. Murtagh (1986), R modifications by R. Ihaka, F. Leisch, M. Maechler |
| `_r/kmeans.py` | `src/library/stats/src/kmns.f`, `R/kmeans.R` | `kmns.f`: Applied Statistics algorithm AS 136 (Hartigan & Wong 1979, "(C) Royal Statistical Society 1979"), double-precision version by B. D. Ripley |
| `_r/stats.py` | `p.adjust`, `quantile(type = 7)`, base `summary.c` long-double `sum`/`mean` | The R Core Team |
| `_r/smooth_spline.py` | `R/smspline.R`, `src/library/stats/src/{sbart.c,sslvrg.f,sgram.f,stxwx.f,sinerp.f,bsplvd.f,bvalue.f,bvalus.f,qsbart.f}`, `src/appl/{dpbfa.f,dpbsl.f,interv.c}` | `sbart.c`: f2c translation of Fortran derived from code by Finbarr O'Sullivan (per the GAMFIT sources) |

Licence: as above, these R sources are distributed under GPL-2 | GPL-3; scTidy
conveys the ports under GPL-3 (`LICENSE`). The AS 136 routine is distributed with R
under R's licence and carries no separate licence statement in R's copy; the same
holds for the MT19937 code in `RNG.c`. Validation is through the R oracle tests of
the calling modules (e.g. `tests/_r/test_r_hclust_oracle.py`, the qvalue/ORA oracles for
`_r/smooth_spline.py`). This notice is not a legal opinion.
