#!/usr/bin/env Rscript --vanilla
# Seurat 5.x FindAllMarkers (wilcox via presto) oracle on synthetic counts.
# Output (arg 1, default "fixture"):
#   data.tsv        log-normalized data triplets (gene index, cell index, x; 1-based)
#   genes.txt, cells.tsv (cell, cluster), levels.txt (factor level order)
#   markers_<case>.tsv  FindAllMarkers output (all columns, %.17g)
suppressPackageStartupMessages({ library(Matrix); library(Seurat); library(jsonlite) })
args <- commandArgs(TRUE); out <- if (length(args)) args[1] else "fixture"
dir.create(out, showWarnings = FALSE, recursive = TRUE)
set.seed(2024)
sizes <- c(c0 = 200, c1 = 160, c2 = 120, c3 = 80, c4 = 40, tiny = 2)
n_genes <- 400
cluster <- rep(names(sizes), sizes)
base <- rgamma(n_genes, shape = 0.6, rate = 0.5)
mu <- matrix(base, n_genes, length(cluster))
for (g in seq_along(sizes)) {
  up <- ((g - 1) * 30 + 1):((g - 1) * 30 + 30)
  mu[up, cluster == names(sizes)[g]] <- mu[up, cluster == names(sizes)[g]] * runif(30, 2, 8)
}
mu[391:400, ] <- 0                                   # never detected
lib <- rlnorm(length(cluster), log(1), 0.3)
counts <- matrix(rnbinom(length(mu), mu = mu * rep(lib, each = n_genes), size = 2), n_genes)
genes <- c(sprintf("GENE%03d", 1:380), sprintf("MT-%02d", 1:5), sprintf("RPL%02d", 1:5), sprintf("ZERO%02d", 1:10))
cells <- sprintf("cell%04d", seq_along(cluster))
dimnames(counts) <- list(genes, cells)
perm <- sample(length(cells))                       # interleave clusters in cell order
counts <- counts[, perm]; cluster <- cluster[perm]
obj <- NormalizeData(CreateSeuratObject(as(counts, "CsparseMatrix"), min.cells = 0, min.features = 0), verbose = FALSE)
lev <- c("c3", "c1", "tiny", "c0", "c4", "c2")
obj$cl <- factor(cluster, levels = lev)
data <- LayerData(obj, layer = "data")
s <- summary(data)
write.table(data.frame(i = s$i, j = s$j, x = sprintf("%.17g", s$x)), file.path(out, "data.tsv"),
            sep = "\t", quote = FALSE, row.names = FALSE)
writeLines(rownames(data), file.path(out, "genes.txt"))
writeLines(lev, file.path(out, "levels.txt"))
write.table(data.frame(cell = colnames(data), cluster = as.character(obj$cl)), file.path(out, "cells.tsv"),
            sep = "\t", quote = FALSE, row.names = FALSE)
cases <- list(
  default  = list(),
  rscript  = list(logfc.threshold = 0.1, min.pct = 0.1, only.pos = TRUE, random.seed = 42,
                  max.cells.per.ident = 60),
  diffpct  = list(min.diff.pct = 0.05, logfc.threshold = 0.25, return.thresh = 0.05),
  downsamp = list(max.cells.per.ident = 25, random.seed = 7, only.pos = FALSE, min.pct = 0.05))
fmt <- function(df) { for (c in names(df)) if (is.numeric(df[[c]])) df[[c]] <- sprintf("%.17g", df[[c]]); df }
for (nm in names(cases)) {
  res <- suppressWarnings(do.call(FindAllMarkers, c(list(object = obj, group.by = "cl", verbose = FALSE), cases[[nm]])))
  res$cluster <- as.character(res$cluster)
  write.table(fmt(res), file.path(out, paste0("markers_", nm, ".tsv")), sep = "\t", quote = FALSE, row.names = FALSE)
}
writeLines(toJSON(list(R = R.version.string, Seurat = as.character(packageVersion("Seurat")),
                       presto = as.character(packageVersion("presto")), cases = cases),
                  auto_unbox = TRUE), file.path(out, "versions.json"))
