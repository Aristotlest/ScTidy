#!/usr/bin/env Rscript --vanilla
# Seurat 5.x vst oracle (FindVariableFeatures selection.method = "vst") on raw counts.
# Input: ../seurat_cell_cycle/fixture (counts.mtx, genes.txt, cells.tsv). Output (arg 1):
# vst_<case>.tsv (per-feature statistics) and provenance.json.
# Two extra features are appended: ZERO00 (all zero) and CONST00 (constant 3).
suppressPackageStartupMessages({ library(Matrix); library(Seurat); library(jsonlite) })
args <- commandArgs(TRUE); out <- if (length(args)) args[1] else "fixture"
src <- file.path(dirname(out), "..", "seurat_cell_cycle", "fixture")
if (length(args) >= 2) src <- args[2]
dir.create(out, showWarnings = FALSE, recursive = TRUE)
counts <- as(readMM(file.path(src, "counts.mtx")), "CsparseMatrix")
genes <- readLines(file.path(src, "genes.txt")); cells <- read.delim(file.path(src, "cells.tsv"))
dimnames(counts) <- list(genes, cells$cell)
extra <- Matrix(3, nrow = 1, ncol = ncol(counts), sparse = TRUE, dimnames = list("CONST00", cells$cell))
counts <- as(rbind(counts, extra), "CsparseMatrix")
nfeat <- 200L
VSTfun <- getFromNamespace("VST", "Seurat")
cases <- list(all = seq_len(ncol(counts)), A_only = which(cells$sample == "A"))
prov <- list()
for (nm in names(cases)) {
  m <- counts[, cases[[nm]]]
  info <- VSTfun(m, nselect = nfeat, verbose = FALSE)
  rownames(info) <- rownames(m)
  obj <- FindVariableFeatures(CreateSeuratObject(m, min.cells = 0, min.features = 0), selection.method = "vst", nfeatures = nfeat, verbose = FALSE)
  vf <- VariableFeatures(obj)
  direct <- rownames(info)[order(info$rank)][seq_len(nfeat)]
  stopifnot(setequal(vf, direct))
  prov[[nm]] <- list(n_cells = ncol(m), n_features = nrow(m), nfeatures = nfeat, order_identical = identical(vf, direct))
  tab <- data.frame(feature = rownames(info), mean = sprintf("%.17g", info$mean), variance = sprintf("%.17g", info$variance), variance.expected = sprintf("%.17g", info$variance.expected), variance.standardized = sprintf("%.17g", info$variance.standardized), rank = info$rank, variable = info$variable)
  write.table(tab, file.path(out, paste0("vst_", nm, ".tsv")), sep = "\t", quote = FALSE, row.names = FALSE)
}
write_json(list(Seurat = as.character(packageVersion("Seurat")), SeuratObject = as.character(packageVersion("SeuratObject")), R = R.version.string, loess_span = 0.3, cases = prov), file.path(out, "provenance.json"), auto_unbox = TRUE, pretty = TRUE)
cat("exported", out, "\n")
