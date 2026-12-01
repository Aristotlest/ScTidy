#!/usr/bin/env Rscript --vanilla
# One native scDblFinder 1.28.0 run, package defaults, random mode. Args: data_dir seed out_csv
suppressPackageStartupMessages({
  library(Matrix); library(SingleCellExperiment); library(scDblFinder); library(jsonlite)
})
a <- commandArgs(TRUE); dir <- a[1]; seed <- as.integer(a[2]); out <- a[3]
stopifnot(as.character(packageVersion("scDblFinder")) == "1.28.0")
counts <- as(readMM(file.path(dir, "counts.genes_by_cells.mtx")), "CsparseMatrix")
dimnames(counts) <- list(readLines(file.path(dir, "gene_ids.tsv")), readLines(file.path(dir, "cell_ids.tsv")))
sce <- SingleCellExperiment(list(counts = counts))
warns <- character()
set.seed(seed)
t0 <- proc.time()[["elapsed"]]
sce <- withCallingHandlers(scDblFinder(sce, verbose = FALSE),
  warning = function(w) { warns <<- c(warns, conditionMessage(w)); invokeRestart("muffleWarning") })
elapsed <- proc.time()[["elapsed"]] - t0
write.csv(data.frame(cell = colnames(sce), score = sprintf("%.17g", sce$scDblFinder.score),
                     class = as.character(sce$scDblFinder.class)), out, row.names = FALSE)
write_json(list(scDblFinder_version = as.character(packageVersion("scDblFinder")),
                xgboost_version = as.character(packageVersion("xgboost")), R_version = R.version.string,
                seed = seed, threshold = metadata(sce)$scDblFinder.threshold, warnings = warns,
                training_fallback = any(grepl("training iteration failed", warns)), elapsed_s = elapsed),
           sub("\\.csv$", ".json", out), auto_unbox = TRUE, digits = I(17))
