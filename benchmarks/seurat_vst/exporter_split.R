#!/usr/bin/env Rscript --vanilla
# Seurat 5+/6 split-layer vst + consensus oracle (FindVariableFeatures on layers split by
# sample, then VariableFeatures = .GetConsensusFeatures). Input: ../seurat_cell_cycle/fixture
# counts plus CONST00 (same as exporter.R). Output (arg 1): vst_split_layers.tsv (per-layer
# standardized variance and rank, %.17g), vst_split_consensus.txt (ordered consensus) and
# provenance_split.json.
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
obj <- CreateSeuratObject(counts, min.cells = 0, min.features = 0)
obj[["RNA"]] <- split(obj[["RNA"]], f = cells$sample)
obj <- FindVariableFeatures(obj, selection.method = "vst", nfeatures = nfeat, verbose = FALSE)
hv <- obj[["RNA"]][[]]
cols <- grep("variance.standardized$|_rank$", colnames(hv), value = TRUE)
tab <- data.frame(feature = rownames(hv), lapply(hv[, cols, drop = FALSE], function(v) sprintf("%.17g", v)), check.names = FALSE)
write.table(tab, file.path(out, "vst_split_layers.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
writeLines(VariableFeatures(obj), file.path(out, "vst_split_consensus.txt"))
write_json(list(Seurat = as.character(packageVersion("Seurat")), SeuratObject = as.character(packageVersion("SeuratObject")),
                R = R.version.string, collate = Sys.getlocale("LC_COLLATE"), nfeatures = nfeat,
                layers = Layers(obj[["RNA"]], search = "counts"), columns = cols),
           file.path(out, "provenance_split.json"), auto_unbox = TRUE, pretty = TRUE)
cat("exported", out, "\n")
