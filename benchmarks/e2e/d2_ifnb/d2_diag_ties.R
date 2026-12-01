# SPDX-License-Identifier: GPL-3.0-or-later
# Diagnostic: R LogNormalize values for a few genes on the R seed-1 retained cells (for tie analysis).
# usage: Rscript --vanilla d2_diag_ties.R DATA_DIR R_RUN_DIR OUT_CSV
local({  # usage guard (repository copy); defines no global variables
  a <- commandArgs(TRUE)
  if (isTRUE(a[1] %in% c('-h', '--help')) || !(length(a) == 3L)) {
    cat('usage: Rscript --vanilla d2_diag_ties.R DATA_DIR R_RUN_DIR OUT_CSV\n')
    quit(save = 'no', status = if (isTRUE(a[1] %in% c('-h', '--help'))) 0L else 2L)
  }
})
suppressPackageStartupMessages({library(Matrix); library(Seurat)})
a <- commandArgs(TRUE); data_dir <- a[1]; rdir <- a[2]; out <- a[3]
rd <- function(f) file.path(data_dir, f)
genes <- make.unique(read.delim(gzfile(rd('GSE96583_batch2.genes.tsv.gz')), header = FALSE)$V2)
rs <- function(mtx, bc, s) { m <- as(readMM(gzfile(rd(mtx))), 'CsparseMatrix'); dimnames(m) <- list(genes, paste0(s, '_', readLines(gzfile(rd(bc))))); m }
m <- cbind(rs('GSM2560248_2.1.mtx.gz', 'GSM2560248_barcodes.tsv.gz', 'ctrl'), rs('GSM2560249_2.2.mtx.gz', 'GSM2560249_barcodes.tsv.gz', 'stim'))
rownames(m) <- gsub('_', '-', rownames(m))
cells <- read.csv(file.path(rdir, 'cells.csv'))$cell
feat <- readLines(file.path(rdir, 'input_features.txt'))
m <- m[feat, cells]
d <- NormalizeData(m, verbose = FALSE)
g <- c('RPL8', 'B2M', 'RPL12', 'RPLP1', 'RPL30', 'NKG7')
write.csv(data.frame(cell = cells, sapply(g, function(x) sprintf('%.17g', d[x, ]))), out, row.names = FALSE)
