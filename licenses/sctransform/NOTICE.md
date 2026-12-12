# Native SCT port provenance

`_kernels/sct_kernels.py` and `spatial/sct.py` implement a bounded native port of the
sctransform 0.4.2 explicit `nb_offset` path, not glmGamPoi. Distributed under
GPL-3.0-or-later for these derived modules. This notice does not relicense other
scTidy components. The new `method='nb'` path is an independent NumPy/SciPy
translation of the inspected MASS `glm.nb` alternating IRLS/theta.ml contract;
it is not copied R source and is not numerically asserted to be bit-identical.

Algorithm sources:
- sctransform 0.4.2 (Christoph Hafemeister, Rahul Satija and contributors),
  GPL-3 | file LICENSE; upstream tag commit
  8efb6929b4dd6da9c0849b5a19380e8fd0c4baeb. Installed 0.4.2 functions inspected:
  vst, fit_nb_offset, reg_model_pars, robust_scale, is_outlier, correct.
- MASS 7.3-65 theta.ml and glm.nb (Venables, Ripley and contributors), GPL-2 | GPL-3.
  The native estimator follows alternating fixed-offset GLM/theta.ml updates;
  it is not an ordinary joint NB maximum-likelihood replacement.
- R stats 4.4 branch bandwidths.R, bandwidths.c, zeroin.c, ksmooth.c:
  Copyright W. N. Venables, B. D. Ripley and R Core Team; GPL-2-or-later.
  R zeroin is based on the Brent algorithm; original C routine attributed in
  R source to G. E. Forsythe, M. A. Malcolm, C. B. Moler and Oleg Keselyov.
  The native port retains SJ pair binning, pilot formulas, default root
  tolerance and normal ksmooth bandwidth/cutoff, rather than substituting KDE.

Reference source snapshots and SHA256 records are maintained in the external
validation directory `spatial-native-sct/`, kept outside this repository.
R is used only to generate synthetic offline validation fixtures. Production
modules do not spawn R or use rpy2. No pySCTransform source was copied.

See COPYING for GPL version 3 terms and UPSTREAM-LICENSE for sctransform's
additional upstream license notice.

Validation reference (2026-11-27): the port is validated against sctransform 0.4.3
(GPL-3 | file LICENSE; R 4.6.2 reference environment) and is labelled
`sctransform_version='0.4.3'`. It was written from the 0.4.2 source listed above.
v2, Poisson and `correct()` outputs are identical between 0.4.2 and 0.4.3.
