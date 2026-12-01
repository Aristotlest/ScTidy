#!/usr/bin/env Rscript --vanilla
# Seurat 5.x ScaleData oracle (linear vars.to.regress, centring/scaling, scale.max).
# Input: ../seurat_cell_cycle/fixture (counts + exported log-normalized data +
# Seurat S/G2M scores). Output (arg 1): covariates.tsv, features.txt and
# scale_<case>.f64 = dense features x cells scale.data, column-major float64.
suppressPackageStartupMessages({ library(Matrix); library(Seurat); library(jsonlite) })
args <- commandArgs(TRUE); out <- if (length(args)) args[1] else "fixture"
src <- file.path(dirname(out), "..", "seurat_cell_cycle", "fixture")
if (length(args) >= 2) src <- args[2]
dir.create(out, showWarnings = FALSE, recursive = TRUE)
counts <- as(readMM(file.path(src, "counts.mtx")), "CsparseMatrix")
genes <- readLines(file.path(src, "genes.txt")); cells <- read.delim(file.path(src, "cells.tsv"))
dimnames(counts) <- list(genes, cells$cell)
scores <- read.delim(file.path(src, "seurat_scores.tsv"), colClasses = "character")
obj <- NormalizeData(CreateSeuratObject(counts), verbose = FALSE)
obj$pct_mt <- 100 * colSums(counts[grep("^SYN000", genes), ]) / colSums(counts)
obj$S.Score <- as.numeric(scores$joined_S); obj$G2M.Score <- as.numeric(scores$joined_G2M)
obj$sample <- cells$sample
obj$const <- 1.5                                  # aliased with the intercept
features <- c(genes[100:399], "ZERO00")            # includes an all-zero feature
cases <- list(
  plain    = list(vars = NULL,                              max = 10),
  regress  = list(vars = c("pct_mt", "S.Score", "G2M.Score"), max = 10),
  factor   = list(vars = c("S.Score", "sample"),           max = 10),
  aliased  = list(vars = c("pct_mt", "const"),             max = 10),
  noclip   = list(vars = c("pct_mt"),                      max = Inf))
for (nm in names(cases)) {
  cs <- cases[[nm]]
  res <- ScaleData(obj, features = features, vars.to.regress = cs$vars, scale.max = cs$max, verbose = FALSE)
  m <- as.matrix(LayerData(res, layer = "scale.data"))
  stopifnot(identical(rownames(m), features), identical(colnames(m), cells$cell))
  con <- file(file.path(out, paste0("scale_", nm, ".f64")), "wb"); writeBin(as.double(m), con, endian = "little"); close(con)
}
cov <- data.frame(cell = cells$cell, pct_mt = sprintf("%.17g", obj$pct_mt), sample = obj$sample)
write.table(cov, file.path(out, "covariates.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
writeLines(features, file.path(out, "features.txt"))
write_json(list(Seurat = as.character(packageVersion("Seurat")), R = R.version.string,
                cases = lapply(cases, function(c) list(vars = c$vars, scale_max = if (is.finite(c$max)) c$max else "Inf"))),
           file.path(out, "provenance.json"), auto_unbox = TRUE, pretty = TRUE)
cat("exported", out, "\n")
