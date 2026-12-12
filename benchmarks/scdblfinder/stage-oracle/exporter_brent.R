#!/usr/bin/env Rscript --vanilla
# R optimize() / Brent_fmin oracle (R 4.6.2 stats, src/library/stats/src/optimize.c).
#
# Records, for fixed test functions, every abscissa optimize() evaluates (in
# order; the last entry is optimize()'s own objective evaluation at the
# minimum) and the returned minimum, as C99 hex floats so the Python port in
# sctidy/qc/_scdblfinder.py (_brent_fmin) can be compared bitwise. The functions
# use only +, -, *, /, abs, floor and %% 1 so both languages compute identical
# doubles. No RNG. Also records scDblFinder 1.28.0 .optimThreshold on a toy table.
# Run: Rscript --vanilla exporter_brent.R <fixture_dir>
suppressPackageStartupMessages(library(jsonlite))
args <- commandArgs(TRUE); out <- args[1]
dir.create(out, showWarnings = FALSE, recursive = TRUE)
hx <- function(v) sprintf("%a", v)
step_vals <- c(3, 1, 2, 0.5, 2, 1.5, 3, 4)
fns <- list(
  quadratic = list(f = function(x) (x - 0.3) * (x - 0.3), lower = 0, upper = 1, tol = NULL),
  quartic_two_minima = list(f = function(x) (x - 0.15) * (x - 0.15) * (x - 0.85) * (x - 0.85) + 0.02 * x,
                            lower = 0, upper = 1, tol = NULL),
  quartic_wide = list(f = function(x) (x - 0.15) * (x - 0.15) * (x - 0.85) * (x - 0.85) + 0.02 * x,
                      lower = -0.5, upper = 1.5, tol = NULL),
  step_plateaus = list(f = function(x) step_vals[floor(x * 7) + 1], lower = 0, upper = 1, tol = NULL),
  sawtooth = list(f = function(x) abs((x * 5) %% 1 - 0.5) + 0.1 * x, lower = 0, upper = 1, tol = NULL),
  abs_tol = list(f = function(x) abs(x - 1/3), lower = -2, upper = 5, tol = 1e-8),
  sqrt2 = list(f = function(x) (x * x - 2) * (x * x - 2), lower = 0, upper = 3, tol = NULL),
  constant = list(f = function(x) 1, lower = 0, upper = 1, tol = NULL),
  nan_left = list(f = function(x) if (x < 0.5) NaN else (x - 0.7) * (x - 0.7), lower = 0, upper = 1,
                  tol = NULL)
)
res <- lapply(names(fns), function(nm) {
  s <- fns[[nm]]
  trace_x <- numeric(0)
  g <- function(x) { trace_x <<- c(trace_x, x); s$f(x) }
  o <- suppressWarnings(if (is.null(s$tol)) optimize(g, c(s$lower, s$upper))
                        else optimize(g, c(s$lower, s$upper), tol = s$tol))
  list(name = nm, lower = hx(s$lower), upper = hx(s$upper),
       tol = hx(if (is.null(s$tol)) .Machine$double.eps^0.25 else s$tol),
       default_tol = is.null(s$tol), minimum = hx(o$minimum), objective = hx(o$objective),
       evaluations = hx(trace_x))
})
# scDblFinder 1.28.0 .optimThreshold on the hand-computed toy table of
# tests/qc/test_scdblfinder_stable_oracle.py (4 reals then 4 artificials).
suppressPackageStartupMessages(library(scDblFinder))
stopifnot(as.character(packageVersion("scDblFinder")) == "1.28.0")
opt <- get(".optimThreshold", asNamespace("scDblFinder"))
toy <- data.frame(score = c(.1, .3, .3, .8, .2, .3, .7, .95),
                  type = rep(c("real", "doublet"), each = 4), src = rep(c("real", "artificial"), each = 4),
                  cluster = 1L, include.in.training = c(TRUE, FALSE, rep(TRUE, 6)))
toy_res <- lapply(c(0, .05, .3), function(rate) {
  list(rate = hx(rate), dbr_sd = hx(.5 * rate + .025), stringency = .7, importance = .25,
       threshold = hx(opt(toy, dbr = rate, dbr.sd = .5 * rate + .025, stringency = .7, dbr.importance = .25)))
})
write_json(list(R_version = R.version.string, default_tol = hx(.Machine$double.eps^0.25),
                scDblFinder_version = as.character(packageVersion("scDblFinder")),
                cases = res, toy_threshold = toy_res),
           file.path(out, "brent_oracle.json"), auto_unbox = TRUE, pretty = TRUE)
cat("brent oracle OK\n")
