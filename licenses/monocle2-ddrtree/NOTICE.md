# Monocle 2 / DDRTree reimplementations

The `sctidy/monocle2_*.py` modules (expression transforms, dispersion and VGAM model
tests, DDRTree ordering, BEAM, branch metrics, smoothing, clustering, ICA ordering,
plots) and `sctidy/ddrtree.py` are independent Python reimplementations of the
formulas and control flow of Monocle 2 and DDRTree. Module docstrings name the
upstream R functions used as references (for example `order_cells.R`:
`extract_ddrtree_ordering`, `select_root_cell`, `orderCells`, `project2MST`;
`normalize_expr_data`, `vstExprs`, `reduceDimension`). `sctidy/_monocle2_ext_common.py`
and the `monocle2_ext_*.py` modules are scTidy extensions, not Monocle behaviour.
`trajectory/ddrtree.py` does not claim bitwise reproduction of DDRTree; see `docs/DDRTREE.md`.
No R runtime is used.

- monocle 2.34.0, Bioconductor 3.20 (git_last_commit `ecfc0d1`), author and
  maintainer Cole Trapnell; https://github.com/cole-trapnell-lab/monocle-release.
  `License: Artistic-2.0` (`monocle-DESCRIPTION`).
- DDRTree 0.1.5 (CRAN), authors Xiaojie Qiu, Cole Trapnell, Qi Mao, Li Wang;
  `License: Artistic License 2.0` (`DDRTree-DESCRIPTION`).
- Validation reference: monocle 2.42.0, VGAM 1.1.14, mgcv 1.9.5 and DDRTree 0.1.6 in
  the R 4.6.2 environment (see `docs/VALIDATION.md`); these versions declare the same
  licences.
- VGAM 1.1-14 (CRAN, `License: GPL-3`): `trajectory/monocle2_smooth.py` reimplements the
  `sm.ns` natural-spline basis and `negbinomial.size` behaviour Monocle 2 calls; the
  GPL version 3 text is the scTidy `LICENSE`.

`Artistic-2.0.txt` is R's copy of the Artistic License 2.0, which the Free Software
Foundation lists as compatible with the GPL. This notice is not a legal opinion.
