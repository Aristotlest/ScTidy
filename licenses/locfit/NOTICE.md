# locfit 1.5-9.12 port (DESeq2 `localDispersionFit` path)

`sctidy/_vendor/deseq2/_locfit.py` is a literal Python translation of the part of
locfit 1.5-9.12 that DESeq2 1.54.0 `localDispersionFit` (R/core.R 2214-2223) uses:
`locfit(logDisps ~ logMeans, data = d[disps >= minDisp*10, ], weights = means[...])`
with every other argument at its default, and `predict()` on new points. Its target is
the same floating-point operation order as the C code. The module is called only by the
native DESeq2 route (`sctidy/_vendor/deseq2/_core.py`) when the parametric dispersion
trend fails (DESeq2's automatic `fitType = "local"` substitution). No R runtime is used,
and no general locfit API is exposed.

Upstream: locfit 1.5-9.12 (CRAN, Date/Publication 2025-03-05),
https://cran.r-project.org/src/contrib/locfit_1.5-9.12.tar.gz,
207,112 bytes, MD5 358f4fde91d135b36ec2a2331d75393b,
SHA-256 fa31b9d407f3557a6fcb7105cbd7b16a32a6fb868a7c60bc38a3e33cb7a39343.
The source tree was read only; nothing in it was built or executed.

Authors (DESCRIPTION): Catherine Loader (aut), Jiayang Sun (ctb), Lucent
Technologies (cph), Andy Liaw (cre). The C sources carry "Copyright (c) 1996-2001
Lucent Technologies". The package README says the code was re-licensed by
Prof. Loader in a version sent to Andy Liaw in 2005, from which the CRAN distribution
is derived.

Licence: GPL (>= 2) (DESCRIPTION). The translation is distributed under GPL-3 as part
of scTidy, which is compatible with GPL (>= 2). Upstream copyright and attribution
remain with the authors above. This notice is not a legal opinion.

Method reference: Loader C. Local Regression and Likelihood. Springer, New York (1999).

Ported functions (file and line of the definition; the full list with the reached
defaults is in the module docstring and in `sctidy/_vendor/deseq2/SOURCE_MANIFEST.json`):

- R/locfit.r: `locfit` 1, `locfit.raw` 48, `predict.locfit` 393, `rbox` 499,
  `preplot.locfit` 584, `preplot.locfit.raw` 653.
- src/S_enter.c: `slocfit` 257, `recoef` 365, `spreplot` 406, `guessnv` 535.
- src/startlf.c: `set_flim` 60, `startlf` 121.
- src/pcomp.c: `noparcomp` 12, `compparcomp` 55, `subparcomp` 125, `addparcomp` 185.
- src/ev_atree.c: `atree_guessnv` 16, `atree_split` 55, `atree_grow` 83,
  `atree_start` 126, `atree_int` 162.
- src/ev_main.c: `findpt` 178, `newsplit` 191.
- src/ev_interp.c: `hermite2` 14, `rectcell_interp` 64, `exvval` 113, `exvvalpv` 159,
  `dointpoint` 227.
- src/procv.c: `procvraw` 16, `procv` 63.
- src/locfit.c: `smpar_init` 32, `likereg` 120, `reginit` 220, `lfinit` 277, `lfiter` 306,
  `use_robust_scale` 325, `locfit` 332.
- src/lf_nbhd.c: `rho` 14, `kordstat` 50, `compbandwid` 94, `nbhd1` 116, `nbhd` 209.
- src/weight.c: `W` 13, `weightsph` 77, `weight` 92.
- src/lf_fitfun.c: `fitfun` 125, `designmatrix` 233.
- src/family.c: `defaultlink` 12, `famgaus` 90.
- src/m_max.c: `max_nr` 171. src/m_jacob.c: `jacob_dec` 31 (`JAC_EIGD`, `jacob_solve`).
- src/m_eigen.c: `e_tol` 17, `eig_dec` 28, `eig_solve` 71. src/m_vector.c (vector helpers).

Not modelled: `comp_vari`/`ressumm` (variances and degrees of freedom; they do not
change the fitted values, so R's "Estimated rdf < 1.0" warning is not reproduced). In
`spreplot` R takes the fitting box from the process-wide static `lfit` of the most
recent fit; the port uses the box of the same fit, which is identical when no other
locfit fit runs between DESeq2's fit and prediction.

Validation: `tests/stats/test_deseq2_locfit.py` compares tree vertices, vertex values and
derivatives, bandwidths, cell structure, the parametric component and predictions
bitwise with R 4.6.2 / locfit 1.5-9.12 on synthetic data. `tests/stats/test_deseq2_dispersion_trend.py`
and `tests/stats/test_pseudobulk_design.py` compare the DESeq2 local-trend route end to end
(rtol 1e-10).
