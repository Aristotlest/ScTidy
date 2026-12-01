# SPDX-License-Identifier: GPL-3.0-or-later
# Doublet ground-truth benchmark, R side. Kang batch2 with demuxlet doublets/ambiguous KEPT; the user's per-library
# route (logNormCounts -> runPCA irlba 50 -> scDblFinder(dims = 50)); set.seed(seed) before EACH library.
# usage: Rscript --vanilla dbl_truth_r.R DATA_DIR OUT_DIR LIBRARY
local({  # usage guard (repository copy); defines no global variables
  a <- commandArgs(TRUE)
  if (isTRUE(a[1] %in% c('-h', '--help')) || !(length(a) == 3L)) {
    cat('usage: Rscript --vanilla dbl_truth_r.R DATA_DIR OUT_DIR LIBRARY\n')
    quit(save = 'no', status = if (isTRUE(a[1] %in% c('-h', '--help'))) 0L else 2L)
  }
})
suppressPackageStartupMessages({library(Matrix); library(Seurat); library(SingleCellExperiment)})
args <- commandArgs(TRUE); data_dir <- args[1]; out <- args[2]; lib <- args[3]
dir.create(out, showWarnings = FALSE, recursive = TRUE)
rd <- function(f) file.path(data_dir, f)
genes <- make.unique(read.delim(gzfile(rd('GSE96583_batch2.genes.tsv.gz')), header = FALSE)$V2)
read_sample <- function(mtx, bc) {
  m <- as(readMM(gzfile(rd(mtx))), 'CsparseMatrix'); b <- readLines(gzfile(rd(bc))); dimnames(m) <- list(genes, b); m }
ctrl <- read_sample('GSM2560248_2.1.mtx.gz', 'GSM2560248_barcodes.tsv.gz')
stim <- read_sample('GSM2560249_2.2.mtx.gz', 'GSM2560249_barcodes.tsv.gz')
ann <- read.delim(gzfile(rd('GSE96583_batch2.total.tsne.df.tsv.gz')), check.names = FALSE)
colnames(ctrl) <- paste0('ctrl_', colnames(ctrl)); colnames(stim) <- paste0('stim_', colnames(stim))
rownames(ann) <- c(colnames(ctrl), colnames(stim))
base <- CreateSeuratObject(cbind(ctrl, stim), min.cells = 3, min.features = 200, meta.data = ann[, c('stim', 'multiplets')])
cells <- colnames(base)[base$stim == lib]
m <- LayerData(base, 'counts')[, cells]
res <- data.frame(cell = cells, demuxlet = base$multiplets[cells]); stats <- list()
for (s in 1:5) {
  set.seed(s); t0 <- proc.time()[['elapsed']]
  sce <- SingleCellExperiment(assays = list(counts = m))
  sce <- scater::logNormCounts(sce)
  sce <- scater::runPCA(sce, ncomponents = 50, BSPARAM = BiocSingular::IrlbaParam())
  d <- scDblFinder::scDblFinder(sce, dims = 50, verbose = FALSE)
  stopifnot(identical(colnames(d), cells))
  res[[paste0('score_s', s)]] <- d$scDblFinder.score
  res[[paste0('class_s', s)]] <- as.character(d$scDblFinder.class)
  stats[[paste0('s', s)]] <- list(seconds = proc.time()[['elapsed']] - t0, n_doublet = sum(d$scDblFinder.class == 'doublet'))
  cat(lib, s, stats[[paste0('s', s)]]$n_doublet, '\n')
}
write.csv(res, file.path(out, paste0('r_', lib, '.csv')), row.names = FALSE)
jsonlite::write_json(list(stats = stats, scDblFinder = as.character(packageVersion('scDblFinder')),
                          xgboost = as.character(packageVersion('xgboost')), R = R.version.string),
                     file.path(out, paste0('r_', lib, '_stats.json')), auto_unbox = TRUE, pretty = TRUE, digits = NA)
