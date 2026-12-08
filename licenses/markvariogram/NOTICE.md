# Mark variogram algorithm provenance

`spatial_variable_features.py` contains a Python adaptation of the translation
mark-variogram calculation in **spatstat.explore 3.6-0**, `markcorr`, `sewsmod`,
`edge.Trans`, and **R 4.4.3 stats**, `density.default` and `bw.nrd0`.
These derived calculations are distributed under **GPL-2.0-or-later**; see
GPL-2.txt. This does not relicense unrelated scTidy modules.

spatstat authors include Adrian Baddeley, Rolf Turner, Ege Rubak and contributors;
R stats is copyright the R Core Team and contributors. See upstream sources:

- https://cran.r-project.org/src/contrib/Archive/spatstat.explore/spatstat.explore_3.6-0.tar.gz
- https://github.com/spatstat/spatstat.explore (R/markcorr.R, R/markvario.R,
  R/edgeRipley.R and smoothing helpers; actual installed namespace definitions
  are the evidence used here, not an asserted Git commit).
- https://svn.r-project.org/R/tags/R-4-4-3/src/library/stats/R/density.R
- https://svn.r-project.org/R/tags/R-4-4-3/src/library/stats/src/massdist.c

**Seurat 5.4.0** (MIT + file LICENSE; Seurat authors, 2021) was inspected as the
interface and numerical oracle: RunMarkVario calls `markvario(normalise=TRUE)`
on dataframe marks, and ComputeRMetric extracts the translation curve at the
nearest r grid point. https://github.com/satijalab/seurat (R/preprocessing.R).
No Seurat source text is incorporated in the Python module.

SOURCE-HASHES.json hashes actual installed DESCRIPTION/license files and
captured runtime function definitions inspected during migration. These are
not tarball hashes or independently verified release-source hashes. Exact
function captures and offline oracle scripts/results are retained under
an external validation directory (`spatial-native-markvariogram/`), kept
outside this repository.

Important semantic detail: dataframe-mark recursion in markcorr does not pass
`internal$Ef` from markvario to each feature. Therefore the Seurat path divides
by `mean(outer(m,m,halfsquarediff))`, i.e. population variance, not sample
variance. This implementation deliberately preserves that observed path.

Only the translation estimate used in Seurat ranking is computed. The unused
isotropic curve, arbitrary windows, binning, alternate smoothers and correction
options are not provided. The default Gaussian FFT gridding calculation is
adapted rather than replaced by a fitted variogram or generic variogram
package. SciPy/NumPy provide mature spatial queries and FFT primitives.
