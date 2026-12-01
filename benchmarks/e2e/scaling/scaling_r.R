# SPDX-License-Identifier: GPL-3.0-or-later
# Growth item 3b scaling route, R side (R 4.6.2 / Seurat 6.0.1 / scDblFinder 1.28.0). One sample, no integration.
# usage: Rscript --vanilla scaling_r.R DATA_DIR OUT_DIR SEED LAUNCH_EPOCH R_SCRIPTS_DIR
# R_SCRIPTS_DIR = directory holding the user's r_scripts (run_seurat_integration.R, run_seurat_clustering.R).
# DATA_DIR = subsets/n<size>/ (matrix.mtx.gz, genes.tsv.gz, barcodes.tsv.gz). LAUNCH_EPOCH = wall time (s) at which
# the runner started this process, used only to report start-up time separately.
# Template d1_full_r.R minus the R reference variants (RANN, exact PCA) and the Stage A exports. Mouse data:
# run_seurat_integration(mitochondrial_pattern = "^mt-"); r_scripts sourced unchanged.
# Input: Seurat::ReadMtx (same readMM_fast reader and make.unique as Read10X, which only accepts genes.tsv
# uncompressed) + CreateSeuratObject(min.cells = 3, min.features = 200).
# Per-stage timing: trace() tracers record the first entry time (and VmHWM) of NormalizeData, FindVariableFeatures,
# ScaleData, RunPCA, FindNeighbors, FindClusters and RunUMAP; they only record time and do not alter arguments.
local({  # usage guard (repository copy); defines no global variables
  a <- commandArgs(TRUE)
  if (isTRUE(a[1] %in% c('-h', '--help')) || !(length(a) == 5L)) {
    cat('usage: Rscript --vanilla scaling_r.R DATA_DIR OUT_DIR SEED LAUNCH_EPOCH R_SCRIPTS_DIR\n')
    quit(save = 'no', status = if (isTRUE(a[1] %in% c('-h', '--help'))) 0L else 2L)
  }
})
args <- commandArgs(TRUE); data_dir <- args[1]; out <- args[2]; seed <- as.integer(args[3]); launch <- as.numeric(args[4])
r_scripts <- args[5]
suppressPackageStartupMessages({library(Matrix); library(Seurat); library(data.table)})
data.table::setDTthreads(1L)
stopifnot(!dir.exists(out)); dir.create(out, recursive = TRUE)
source(file.path(r_scripts, 'run_seurat_integration.R'))
source(file.path(r_scripts, 'run_seurat_clustering.R'))
# Load the namespaces the route uses inside the functions so their load time is start-up, not stage time.
suppressPackageStartupMessages(invisible(lapply(c('scDblFinder', 'scater', 'BiocSingular', 'SingleCellExperiment',
                                                    'harmony', 'future', 'presto', 'uwot', 'RcppAnnoy', 'irlba'),
                                                  requireNamespace, quietly = TRUE)))
now <- function() as.numeric(Sys.time())
hwm <- function() as.numeric(sub('^VmHWM:\\s*([0-9]+) kB$', '\\1', grep('^VmHWM', readLines('/proc/self/status'), value = TRUE))) / 1024^2
marks <- new.env()
mark <- function(nm) if (!exists(nm, envir = marks, inherits = FALSE)) assign(nm, c(now(), hwm()), envir = marks)
for (fn in c('NormalizeData', 'FindVariableFeatures', 'ScaleData', 'RunPCA', 'FindNeighbors', 'FindClusters', 'RunUMAP')) {
  suppressMessages(trace(fn, tracer = substitute(mark(F), list(F = fn)), where = asNamespace('Seurat'), print = FALSE))
}
# Amendment 2026-11-29: explicit expected doublet rate for every size (one sample). run_seurat_integration (r_scripts,
# unchanged) calls scDblFinder::scDblFinder(sce, dims = max_pcs, verbose = FALSE) without dbr; this entry tracer sets
# the argument dbr = DBR in the call frame before any scDblFinder code runs, which is equivalent to calling
# scDblFinder(..., dbr = 0.0788) (dbr is then range-checked by .checkPropArg as a user-supplied value). The tracer
# also records the dbr value seen at entry and the number of calls.
DBR <- 0.0788
dbr_calls <- new.env(); dbr_calls$n <- 0L; dbr_calls$seen <- numeric()
invisible(suppressMessages(trace('scDblFinder', tracer = quote({
  dbr <- DBR
  dbr_calls$n <- dbr_calls$n + 1L; dbr_calls$seen <- c(dbr_calls$seen, dbr)
}), where = asNamespace('scDblFinder'), print = FALSE)))
t_ready <- now()
tm <- list(); seg <- list()

t0 <- now()
counts <- ReadMtx(mtx = file.path(data_dir, 'matrix.mtx.gz'), cells = file.path(data_dir, 'barcodes.tsv.gz'),
                  features = file.path(data_dir, 'genes.tsv.gz'), feature.column = 2)
base <- CreateSeuratObject(counts, project = 'neurons', min.cells = 3, min.features = 200)
t1 <- now(); tm$read <- t1 - t0
rm(counts); invisible(gc())
writeLines(rownames(base), file.path(out, 'input_features.txt')); writeLines(colnames(base), file.path(out, 'input_cells.txt'))
mito_genes <- grep('^mt-', rownames(base), value = TRUE)
writeLines(mito_genes, file.path(out, 'mito_genes.txt'))
t_int0 <- now()
obj <- run_seurat_integration(list(neurons = base), random_seed = seed, cpu_threads = 1L, mitochondrial_pattern = '^mt-')
t_int1 <- now()
stopifnot(dbr_calls$n == 1L, isTRUE(all.equal(dbr_calls$seen, DBR, tolerance = 0)))
stopifnot(all(colnames(obj) %in% colnames(base)), isTRUE(all.equal(unname(Embeddings(obj, 'harmony')), unname(Embeddings(obj, 'pca')), tolerance = 0)))
m <- function(nm) get(nm, envir = marks)[1]
tm$doublets_pctmt <- m('NormalizeData') - t_int0
tm$normalize <- m('FindVariableFeatures') - m('NormalizeData')
tm$hvg <- m('ScaleData') - m('FindVariableFeatures')
tm$scale <- m('RunPCA') - m('ScaleData')
tm$pca <- t_int1 - m('RunPCA')
hvg <- VariableFeatures(obj)
n_doublet_removed <- ncol(base) - ncol(obj)
rm(base); invisible(gc())

t_cl0 <- now()
cl <- run_seurat_clustering(obj, random_seed = seed, dims = 1:30, reduction = 'pca')
t_cl1 <- now()
tm$snn <- m('FindClusters') - m('FindNeighbors')
tm$louvain <- m('RunUMAP') - m('FindClusters')
tm$umap <- t_cl1 - m('RunUMAP')
tm$clustering_fn_other <- (m('FindNeighbors') - t_cl0)
res <- seq(0.1, 0.9, by = 0.1)

# FindAllMarkers exactly as find_all_cluster_markers.R calls it (its defaults), on resolution 0.5.
t0 <- now()
mk <- FindAllMarkers(cl, group.by = 'RNA_snn_res.0.5', logfc.threshold = 0.1, min.pct = 0.1, only.pos = TRUE,
                     assay = 'RNA', random.seed = 42, max.cells.per.ident = 2000, verbose = FALSE)
tm$markers <- now() - t0
t_end <- now()
tm$total_compute <- t_end - t_ready
peak_compute <- hwm()

t0 <- now()
writeLines(hvg, file.path(out, 'hvg.txt'))
write.csv(obj[['RNA']][[]], file.path(out, 'hvf.csv'))
write.csv(Embeddings(obj, 'pca'), file.path(out, 'pca.csv'))
md <- cl@meta.data
clus <- md[, paste0('RNA_snn_res.', res)]
stopifnot(identical(rownames(md), colnames(obj)))
write.csv(data.frame(cell = rownames(md), pct_mt = sprintf('%.17g', md$pct_mt), doublet_score = md$doublet_score,
                     clus, check.names = FALSE), file.path(out, 'cells.csv'), row.names = FALSE)
write.csv(Embeddings(cl, 'umap'), file.path(out, 'umap.csv'))
mk$p_val <- sprintf('%.17g', mk$p_val); mk$p_val_adj <- sprintf('%.17g', mk$p_val_adj)
mk$avg_log2FC <- sprintf('%.17g', mk$avg_log2FC)
write.csv(mk, file.path(out, 'markers_res0.5.csv'), row.names = FALSE)
tm$write_outputs <- now() - t0
hw <- do.call(rbind, lapply(ls(marks), function(k) data.frame(stage_entry = k, epoch = get(k, envir = marks)[1],
                                                                 vmhwm_gib = get(k, envir = marks)[2])))
write.csv(hw, file.path(out, 'r_stage_marks.csv'), row.names = FALSE)

writeLines(c(paste('R', R.version$major, R.version$minor), paste('Seurat', packageVersion('Seurat')),
             paste('SeuratObject', packageVersion('SeuratObject')), paste('scDblFinder', packageVersion('scDblFinder')),
             paste('presto', packageVersion('presto')), paste('RcppAnnoy', packageVersion('RcppAnnoy')),
             paste('irlba', packageVersion('irlba')), paste('uwot', packageVersion('uwot')),
             paste('data.table', packageVersion('data.table')), paste('dt_threads', data.table::getDTthreads()),
             paste('seed', seed), paste('dbr', DBR), paste('dbr_scDblFinder_calls', dbr_calls$n),
             paste('dbr_seen_at_scDblFinder_entry', paste(dbr_calls$seen, collapse = ',')),
             paste('input_cells', ncol(obj) + n_doublet_removed),
             paste('input_features', nrow(obj)), paste('doublets_removed', n_doublet_removed),
             paste('cells_retained', ncol(obj)), paste('features', nrow(obj)), paste('n_mito_genes', length(mito_genes)),
             paste('startup_s', round(t_ready - launch, 2)),
             paste('time', names(tm), round(unlist(tm), 2)),
             paste('peak_vmhwm_gib_after_markers', round(peak_compute, 3)),
             grep('^VmHWM', readLines('/proc/self/status'), value = TRUE)), file.path(out, 'r_session.txt'))
cat('R done seed', seed, ':', ncol(obj), 'cells\n')
