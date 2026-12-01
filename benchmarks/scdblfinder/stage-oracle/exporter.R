#!/usr/bin/env Rscript --vanilla
# =====================================================================
# Deterministic-stage oracle exporter for scDblFinder 1.28.0.
#
# READ-ONLY use of the installed package: it calls the public/internal
# DETERMINISTIC helpers on FIXED inputs and records their exact outputs.
# No doublet simulation, no RNG, no package edits. The inputs are the
# very matrices/score vectors the matching Python test feeds its own
# deterministic stages, so any difference is a numeric/algorithm gap,
# not a sampling difference.
#
# Stages captured:
#   * cxds2(x, whichDbls, ntop)            -> per-cell CXDS score
#   * doubletThresholding(d, ..., optim)   -> optimised threshold
#
# Output: CSV + JSON under the output dir given as arg 1.
# =====================================================================
suppressPackageStartupMessages({
  library(Matrix); library(scDblFinder); library(jsonlite)
})
args <- commandArgs(TRUE)
outdir <- if (length(args) >= 1) args[1] else "."
dir.create(outdir, showWarnings = FALSE, recursive = TRUE)
stopifnot(as.character(packageVersion("scDblFinder")) == "1.28.0")
ns <- asNamespace("scDblFinder")

js <- function(v, p) write_json(v, p, auto_unbox = TRUE, pretty = TRUE, digits = 17, null = "null")

# ---------------------------------------------------------------------
# Input: a fixed counts matrix written by the Python generator as a dense
# CSV in genes x cells orientation (R convention). Column names c0..c{n-1}
# are the cell ids; the first `nreal` columns are "real" cells and the rest
# are artificial doublets (so whichDbls = nreal+1 .. ncol).
# ---------------------------------------------------------------------
counts_path <- file.path(outdir, "cxds_counts.csv")       # genes x cells, header = cell ids
meta_path   <- file.path(outdir, "cxds_meta.json")         # list(nreal=, ntop=)
stopifnot(file.exists(counts_path), file.exists(meta_path))

meta <- fromJSON(meta_path)
nreal <- as.integer(meta$nreal)
ntop  <- as.integer(meta$ntop)

m <- as.matrix(read.csv(counts_path, row.names = 1, check.names = FALSE))
storage.mode(m) <- "double"
x <- Matrix(m, sparse = TRUE)                              # genes x cells
ncells <- ncol(x)
stopifnot(nreal >= 1, nreal <= ncells)
whichDbls <- if (nreal < ncells) seq.int(nreal + 1L, ncells) else c()

cxds <- cxds2(x, whichDbls = whichDbls, ntop = ntop)
cxds <- as.numeric(cxds)
write.csv(data.frame(cell = colnames(x), cxds_score = cxds),
          file.path(outdir, "cxds_score.csv"), row.names = FALSE)

# ---------------------------------------------------------------------
# Threshold oracle: .optimThreshold on a fixed per-cell data.frame.
#
# We bypass the dbr/.gdbr/.estimateHeterotypicDbRate wrappers by passing
# explicit dbr + dbr.sd, so the recorded cost table isolates the shared
# cost function (.prop.dev^2 + 2(1-stringency)FNR + 2 stringency FPR).
# `ths` makes .optimThreshold return the full per-threshold cost table;
# we also record the continuous Brent optimum optimize() returns, which
# Python's exhaustive breakpoint search is NOT expected to match exactly.
#
# Single cluster => eFN = 0 (matches Python's default random mode).
# ---------------------------------------------------------------------
thr_in <- file.path(outdir, "threshold_input.json")
if (file.exists(thr_in)) {
  ti <- fromJSON(thr_in)
  n_in <- length(ti$score)
  d <- data.frame(
    score = as.numeric(ti$score),
    type  = factor(ti$type, levels = c("real", "doublet")),
    cluster = rep(1L, n_in),
    include.in.training = if (!is.null(ti$include)) as.logical(ti$include) else rep(TRUE, n_in),
    stringsAsFactors = FALSE
  )
  d$src <- as.character(d$type)                    # .optimThreshold reads d$src
  ths_grid <- as.numeric(ti$ths_grid)
  optimThreshold <- get(".optimThreshold", ns)
  res <- lapply(seq_len(nrow(as.data.frame(ti$cases))), function(k) {
    cs <- ti$cases[k, ]
    tbl <- optimThreshold(d, dbr = as.numeric(cs$dbr), dbr.sd = as.numeric(cs$dbr_sd),
                          ths = ths_grid, stringency = as.numeric(cs$stringency),
                          dbr.importance = as.numeric(cs$importance))
    brent <- optimThreshold(d, dbr = as.numeric(cs$dbr), dbr.sd = as.numeric(cs$dbr_sd),
                            stringency = as.numeric(cs$stringency),
                            dbr.importance = as.numeric(cs$importance))
    list(name = as.character(cs$name), dbr = as.numeric(cs$dbr),
         dbr_sd = as.numeric(cs$dbr_sd), stringency = as.numeric(cs$stringency),
         importance = as.numeric(cs$importance),
         ths = tbl$threshold, FNR = tbl$FNR, FPR = tbl$FPR, dev = tbl$dev,
         cost = tbl$cost, brent_threshold = as.numeric(brent))
  })
  js(list(ths_grid = ths_grid, score = as.numeric(d$score),
          type = as.character(d$type), include = as.logical(d$include.in.training),
          cases = res),
     file.path(outdir, "threshold_score.json"))
}

js(list(
  scDblFinder_version = as.character(packageVersion("scDblFinder")),
  R_version = R.version.string,
  nreal = nreal, ncells = ncells, ntop = ntop,
  whichDbls_1based = if (length(whichDbls)) whichDbls else NULL
), file.path(outdir, "stage_provenance.json"))

cat("stage-oracle export OK:", outdir, "\n")
