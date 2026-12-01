"""R preamble restoring dplyr's underscored verbs for Monocle 2 oracles.

monocle 2.42.0 (Bioc 3.24) still calls ``dplyr::group_by_()`` and
``dplyr::select_()`` (estimateDispersions, plot_cell_trajectory,
selectTopMarkers, classifyCells, calculateMarkerSpecificity), which are
defunct in dplyr 1.2.x. This preamble re-implements the dplyr 1.1.4
data-frame methods (``group_by_.data.frame`` / ``select_.data.frame`` with
``compat_lazy_dots``: strings parsed to expressions, numbers and symbols kept,
then forwarded to ``group_by()`` / ``select()``), minus the deprecation
warnings. It is installed in the dplyr namespace (``dplyr::`` calls) and in
monocle's import environment (``importFrom(dplyr, group_by_, select_)``).

Oracle-side only: the R script under test is sourced unchanged and ScTidy's
Python ports are not affected. Prepend to an R oracle script before monocle
is attached.
"""

MONOCLE2_DPLYR_SHIM = r'''local({
  suppressPackageStartupMessages({loadNamespace("dplyr"); loadNamespace("monocle")})
  lazy_dots <- function(.dots, env, ...) {
    dots <- if (inherits(.dots, "formula")) list(.dots) else unclass(.dots)
    dots <- c(dots, list(...))
    for (i in seq_along(dots)) {
      x <- dots[[i]]
      dots[[i]] <- if (rlang::is_quosure(x)) x else if (rlang::is_formula(x)) rlang::as_quosure(x, env) else
        switch(typeof(x), symbol = , language = rlang::new_quosure(x, env),
               character = rlang::parse_quo(x[[1]], env),
               logical = , integer = , double = rlang::new_quosure(x[[1]], env),
               stop("monocle2 dplyr shim: cannot convert a ", typeof(x), " to a quosure"))
    }
    names(dots) <- rlang::names2(dots)
    dots
  }
  group_by_ <- function(.data, ..., .dots = list(), add = FALSE) {
    dots <- lazy_dots(.dots, parent.frame(), ...)
    dplyr::group_by(.data, !!!dots, .add = add, .drop = dplyr::group_by_drop_default(.data))
  }
  select_ <- function(.data, ..., .dots = list()) {
    dots <- lazy_dots(.dots, parent.frame(), ...)
    dplyr::select(.data, !!!dots)
  }
  environment(group_by_) <- environment(select_) <- environment()
  imports <- parent.env(asNamespace("monocle"))
  for (nm in c("group_by_", "select_")) {
    fn <- get(nm)
    utils::assignInNamespace(nm, fn, ns = "dplyr")
    locked <- bindingIsLocked(nm, imports)
    if (locked) unlockBinding(nm, imports)
    assign(nm, fn, envir = imports)
    if (locked) lockBinding(nm, imports)
  }
})
'''
