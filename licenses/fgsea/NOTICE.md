# fgsea multilevel GSEA port

`sctidy/_fgsea_core.py` ports the fgsea 1.40.0 C++ kernels (`src/util.cpp`,
`fastGSEA.cpp`, `esCalculation.{h,cpp}`, `fgseaMultilevelSupplement.cpp`: the
`boost::mt19937` stream, `uid_wrapper`/`combination` sampling, the segment-tree
cumulative GSEA statistic and the `EsRuler` adaptive multilevel splitting).
`sctidy/fgsea_gsea.py::fgsea_multilevel` ports the R-level flow of
`fgsea::fgseaMultilevel` (fgsea 1.40). Floating-point evaluation order follows the C++
sources; inner loops use numba. No R runtime is used.

- Upstream: fgsea 1.40.0, Bioconductor 3.24 (git_last_commit `a32f814`); authors
  Gennady Korotkevich, Vladimir Sukhov, Nikita Golikov, Nikolay Budin, Nikita Gusak,
  Zieman Mark and Alexey Sergushichev (maintainer), as listed in `Authors@R`.
  `fgsea-DESCRIPTION` is the installed DESCRIPTION (R 4.6.2 reference environment).
- Licence: `MIT + file LICENCE`; `fgsea-LICENCE` is the installed licence file
  (YEAR 2016-2019, COPYRIGHT HOLDER Alexey Sergushichev, with the full MIT text). The
  notice must be retained with the ports.

The clusterProfiler `GSEA` port in the same files (enrichit 0.2.7 multilevel engine)
is recorded in `licenses/clusterprofiler/`. Validation: `tests/stats/test_fgsea_gsea_oracle.py`
(fgsea 1.40.0) and `tests/stats/test_cp_gsea_r_oracle.py` (clusterProfiler `GSEA`). This notice is not a legal opinion.
