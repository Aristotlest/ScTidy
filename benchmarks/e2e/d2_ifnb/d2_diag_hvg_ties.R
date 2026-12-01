# SPDX-License-Identifier: GPL-3.0-or-later
# D2 full route, R side (R 4.6.2 / Seurat 6.0.1 / harmony 2.1.0 / scDblFinder 1.28.0).
# usage: Rscript --vanilla d2_full_r.R DATA_DIR OUT_DIR SEED
# Runs the user's r_scripts unchanged: run_seurat_integration() (per-sample scDblFinder dims=50,
# merge, LogNormalize, vst 2000 per layer + consensus, ScaleData regressing pct_mt, RunPCA 50,
# HarmonyIntegration lambda=1) and run_seurat_clustering() (harmony dims 1:30, k=20, Annoy kNN,
# Louvain 0.1-0.9). Then FindAllMarkers with find_all_cluster_markers.R defaults at resolution 0.5,
# and the two R reference variants: nn.method='rann' and RunPCA(approx=FALSE).
# (Header above copied from d2_full_r.R in the original; this diagnostic's own usage:
#  Rscript --vanilla d2_diag_hvg_ties.R DATA_DIR OUT_DIR R_RUN_DIR -- OUT_DIR must exist.)
local({  # usage guard (repository copy); defines no global variables
  a <- commandArgs(TRUE)
  if (isTRUE(a[1] %in% c('-h', '--help')) || !(length(a) == 3L)) {
    cat('usage: Rscript --vanilla d2_diag_hvg_ties.R DATA_DIR OUT_DIR R_RUN_DIR\n')
    quit(save = 'no', status = if (isTRUE(a[1] %in% c('-h', '--help'))) 0L else 2L)
  }
})
suppressPackageStartupMessages({library(Matrix); library(Seurat)})
args <- commandArgs(TRUE); data_dir <- args[1]; OUT <- args[2]; OUT_R <- args[3]
stopifnot(dir.exists(OUT))
rd <- function(f) file.path(data_dir, f)
tm <- list(); tic <- function() proc.time()[['elapsed']]

# Input: identical to d2_harmony_probe.R (demuxlet singlets; CreateSeuratObject min.cells=3, min.features=200).
# Gene symbols (column 2), made unique as R/Seurat users do; Ensembl IDs would make ^MT- match nothing.
genes <- make.unique(read.delim(gzfile(rd('GSE96583_batch2.genes.tsv.gz')), header = FALSE)$V2)
read_sample <- function(mtx, bc) {
  m <- as(readMM(gzfile(rd(mtx))), 'CsparseMatrix'); b <- readLines(gzfile(rd(bc)))
  stopifnot(nrow(m) == length(genes), ncol(m) == length(b)); dimnames(m) <- list(genes, b); m
}
ctrl <- read_sample('GSM2560248_2.1.mtx.gz', 'GSM2560248_barcodes.tsv.gz')
stim <- read_sample('GSM2560249_2.2.mtx.gz', 'GSM2560249_barcodes.tsv.gz')
ann <- read.delim(gzfile(rd('GSE96583_batch2.total.tsne.df.tsv.gz')), check.names = FALSE)
stopifnot(nrow(ann) == ncol(ctrl) + ncol(stim), all(ann$stim == rep(c('ctrl', 'stim'), c(ncol(ctrl), ncol(stim)))))
colnames(ctrl) <- paste0('ctrl_', colnames(ctrl)); colnames(stim) <- paste0('stim_', colnames(stim))
rownames(ann) <- c(colnames(ctrl), colnames(stim))
counts <- cbind(ctrl, stim); keep <- ann$multiplets == 'singlet'
counts <- counts[, keep]; ann <- ann[keep, c('stim', 'cell', 'ind')]; colnames(ann)[2] <- 'cell_type'
base <- CreateSeuratObject(counts, min.cells = 3, min.features = 200, meta.data = ann)
# Diagnostic: full-precision vst standardized variance in each layer for the R run's retained cells.
cells <- read.csv(file.path(OUT_R, 'cells.csv'))$cell
x <- subset(base, cells = cells)
x[['RNA']] <- split(x[['RNA']], f = sub('_.*', '', colnames(x)))
x <- NormalizeData(x, verbose = FALSE); x <- FindVariableFeatures(x, verbose = FALSE)
hv <- x[['RNA']][[]]
cols <- grep('variance.standardized|_rank$|variance$|mean$', colnames(hv), value = TRUE)
out <- data.frame(feature = rownames(hv), lapply(hv[, cols], function(v) sprintf('%.17g', v)), check.names = FALSE)
write.csv(out, file.path(OUT, 'r_vst_fullprec.csv'), row.names = FALSE)
writeLines(VariableFeatures(x), file.path(OUT, 'r_consensus.txt'))
cat('done\n')
