#!/usr/bin/env Rscript --vanilla
# Seurat 5.x AddModuleScore / CellCycleScoring oracle on fixed inputs.
# Exports the exact log-normalized `data` layer (CSC @x/@i/@p, binary float64/int32)
# so Python scores the identical matrix, plus per-cell scores and phases for:
#   joined  : one data layer, CellCycleScoring + two AddModuleScore cases
#   ties    : data = log1p(counts) (exact-tie means; Matrix::rowMeans order)
#   split   : merged per-sample objects (Seurat v5 split layers), CellCycleScoring
suppressPackageStartupMessages({ library(Matrix); library(Seurat); library(jsonlite) })
args <- commandArgs(TRUE); dir <- if (length(args)) args[1] else "fixture"
counts <- as(readMM(file.path(dir, "counts.mtx")), "CsparseMatrix")
genes <- readLines(file.path(dir, "genes.txt"))
cells <- read.delim(file.path(dir, "cells.tsv"))
dimnames(counts) <- list(genes, cells$cell)
modules <- fromJSON(file.path(dir, "modules.json"))
cc <- Seurat::cc.genes.updated.2019
s_use <- intersect(cc$s.genes, genes); g_use <- intersect(cc$g2m.genes, genes)

joined <- NormalizeData(CreateSeuratObject(counts), verbose = FALSE)
data <- LayerData(joined, layer = "data")
stopifnot(identical(rownames(data), genes), identical(colnames(data), cells$cell))
data <- as(data, "CsparseMatrix")
con <- file(file.path(dir, "data_x.f64"), "wb"); writeBin(as.double(data@x), con, endian = "little"); close(con)
con <- file(file.path(dir, "data_i.i32"), "wb"); writeBin(as.integer(data@i), con, size = 4, endian = "little"); close(con)
con <- file(file.path(dir, "data_p.i32"), "wb"); writeBin(as.integer(data@p), con, size = 4, endian = "little"); close(con)

cc_joined <- CellCycleScoring(joined, s.features = s_use, g2m.features = g_use)
m1 <- AddModuleScore(joined, features = unname(modules), ctrl = 50, name = "Mod", seed = 1)
m2 <- AddModuleScore(joined, features = unname(modules), nbin = 10, ctrl = 100, name = "Mod", seed = 7)

# tie-heavy case: integer-derived values => many genes with equal value multisets
ties <- CreateSeuratObject(counts)
tie_data <- as(log1p(counts), "CsparseMatrix")
LayerData(ties, layer = "data") <- tie_data
con <- file(file.path(dir, "ties_x.f64"), "wb"); writeBin(as.double(tie_data@x), con, endian = "little"); close(con)
stopifnot(identical(tie_data@i, data@i), identical(tie_data@p, data@p))
cc_ties <- CellCycleScoring(ties, s.features = s_use, g2m.features = g_use)
m3 <- AddModuleScore(ties, features = unname(modules), ctrl = 50, name = "Mod", seed = 1)

objs <- lapply(split(cells$cell, factor(cells$sample, levels = unique(cells$sample))),
               function(cs) CreateSeuratObject(counts[, cs]))
merged <- merge(objs[[1]], objs[-1])
merged <- NormalizeData(merged, verbose = FALSE)
layers <- Layers(merged[["RNA"]], search = "data")
cc_split <- CellCycleScoring(merged, s.features = s_use, g2m.features = g_use)
cc_split <- cc_split[[]][cells$cell, ]

out <- data.frame(cell = cells$cell,
  joined_S = cc_joined$S.Score, joined_G2M = cc_joined$G2M.Score, joined_Phase = cc_joined$Phase,
  mod1_A = m1$Mod1, mod1_B = m1$Mod2, mod2_A = m2$Mod1, mod2_B = m2$Mod2,
  ties_S = cc_ties$S.Score, ties_G2M = cc_ties$G2M.Score, ties_Phase = cc_ties$Phase,
  mod3_A = m3$Mod1, mod3_B = m3$Mod2,
  split_S = cc_split$S.Score, split_G2M = cc_split$G2M.Score, split_Phase = cc_split$Phase)
write.table(format(out, digits = 17), file.path(dir, "seurat_scores.tsv"), sep = "\t",
            quote = FALSE, row.names = FALSE)
write_json(list(Seurat = as.character(packageVersion("Seurat")),
                SeuratObject = as.character(packageVersion("SeuratObject")),
                R = R.version.string, RNGkind = RNGkind(), split_layers = layers,
                s_used = length(s_use), g2m_used = length(g_use),
                dim = dim(data), nnz = length(data@x)),
           file.path(dir, "provenance.json"), auto_unbox = TRUE, pretty = TRUE)
cat("exported", dir, "\n")
