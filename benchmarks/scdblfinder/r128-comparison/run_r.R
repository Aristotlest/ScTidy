#!/usr/bin/env Rscript --vanilla
# One native scDblFinder 1.28.0 run. Args: scenario_dir mode(random|cluster)
# seed out_csv. dbr = the planted rate (scenario.json); all other arguments are
# package defaults. Warnings are recorded; the training-fallback warning is
# kept in the output so the comparison can reject the run (criterion A4).
suppressPackageStartupMessages({
  library(Matrix); library(SingleCellExperiment); library(scDblFinder); library(jsonlite)
})
a <- commandArgs(TRUE); dir <- a[1]; mode <- a[2]; seed <- as.integer(a[3]); out <- a[4]
stopifnot(as.character(packageVersion("scDblFinder")) == "1.28.0", mode %in% c("random", "cluster"))
s <- fromJSON(file.path(dir, "scenario.json"))
cells <- read.csv(file.path(dir, "cells.csv"))
counts <- as(readMM(file.path(dir, "counts.mtx")), "CsparseMatrix")
dimnames(counts) <- list(readLines(file.path(dir, "genes.txt")), cells$cell)
sce <- SingleCellExperiment(list(counts = counts))
cl <- if (mode == "cluster") cells$cluster else NULL
warns <- character()
set.seed(seed)
t0 <- proc.time()[["elapsed"]]
sce <- withCallingHandlers(
  scDblFinder(sce, clusters = cl, dbr = s$rate, verbose = FALSE),
  warning = function(w) { warns <<- c(warns, conditionMessage(w)); invokeRestart("muffleWarning") })
elapsed <- proc.time()[["elapsed"]] - t0
write.csv(data.frame(cell = colnames(sce), score = sprintf("%.17g", sce$scDblFinder.score),
                     class = as.character(sce$scDblFinder.class)), out, row.names = FALSE)
write_json(list(scDblFinder_version = as.character(packageVersion("scDblFinder")),
                xgboost_version = as.character(packageVersion("xgboost")),
                R_version = R.version.string, seed = seed, mode = mode, dbr = s$rate,
                threshold = metadata(sce)$scDblFinder.threshold, warnings = warns,
                training_fallback = any(grepl("training iteration failed", warns)),
                elapsed_s = elapsed),
           sub("\\.csv$", ".json", out), auto_unbox = TRUE, digits = I(17))
