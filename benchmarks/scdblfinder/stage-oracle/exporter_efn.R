#!/usr/bin/env Rscript --vanilla
# Homotypic-allowance (eFN > 0) oracle for scDblFinder 1.28.0 .optimThreshold.
#
# Read-only use of the installed package on a FIXED multi-cluster table built
# here (set.seed only creates the table). Artificial rows are named rDbl.*
# (random-origin, eligible for the homotypic allowance) and dbl.* (cluster-
# based, not eligible), so .optimThreshold computes
#   eFN = #rDbl. * propHomotypic(real clusters)
# and uses it in .FNR. Captured: eFN, the per-threshold FNR/FPR/dev/cost table
# and the Brent optimum, for two stringencies.
# Run: Rscript --vanilla exporter_efn.R <fixture_dir>
suppressPackageStartupMessages({library(scDblFinder); library(jsonlite)})
args <- commandArgs(TRUE); out <- args[1]
stopifnot(as.character(packageVersion("scDblFinder")) == "1.28.0")
ns <- asNamespace("scDblFinder")
set.seed(20261121)
nreal <- 60L; n_r <- 24L; n_d <- 16L
cl_real <- rep(1:3, times = c(30L, 20L, 10L))
d <- data.frame(
  score = c(rbeta(nreal, 2, 6), rbeta(n_r, 3, 3), rbeta(n_d, 6, 2)),
  src = c(rep("real", nreal), rep("artificial", n_r + n_d)),
  cluster = c(cl_real, sample(1:3, n_r, TRUE), sample(1:3, n_d, TRUE)),
  stringsAsFactors = FALSE)
d$type <- ifelse(d$src == "real", "real", "doublet")
d$include.in.training <- d$src == "real"
row.names(d) <- c(sprintf("cell%02d", seq_len(nreal)), sprintf("rDbl.%02d", seq_len(n_r)),
                  sprintf("dbl.%02d", seq_len(n_d)))
eFN <- sum(grepl("^rDbl\\.", row.names(d))) * propHomotypic(d$cluster[d$src == "real"])
ths <- sort(unique(c(0, d$score, 1)))
opt <- get(".optimThreshold", ns)
cases <- lapply(c(0.5, 0.7), function(st) {
  dbr <- 0.1; sd <- 0.5 * dbr + 0.025
  tbl <- opt(d, dbr = dbr, dbr.sd = sd, ths = ths, stringency = st)
  list(dbr = dbr, dbr_sd = sd, stringency = st, FNR = tbl$FNR, FPR = tbl$FPR,
       dev = tbl$dev, cost = tbl$cost,
       brent_threshold = opt(d, dbr = dbr, dbr.sd = sd, stringency = st))
})
write_json(list(scDblFinder_version = as.character(packageVersion("scDblFinder")),
                R_version = R.version.string, ids = row.names(d), score = d$score,
                type = d$type, cluster = d$cluster, include = d$include.in.training,
                eFN = eFN, ths_grid = ths, cases = cases),
           file.path(out, "threshold_efn.json"), auto_unbox = TRUE, digits = I(17), pretty = TRUE)
cat("efn oracle OK\n")
