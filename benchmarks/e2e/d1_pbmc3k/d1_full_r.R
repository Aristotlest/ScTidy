# SPDX-License-Identifier: GPL-3.0-or-later
# D1 full route, R side (R 4.6.2 / Seurat 6.0.1 / scDblFinder 1.28.0). PBMC3k, single sample, no integration.
# usage: Rscript --vanilla d1_full_r.R DATA_DIR OUT_DIR SEED R_SCRIPTS_DIR
# R_SCRIPTS_DIR = directory holding the user's r_scripts (run_seurat_integration.R, run_seurat_clustering.R).
# DATA_DIR = the 10x filtered_gene_bc_matrices/hg19 directory (matrix.mtx, genes.tsv, barcodes.tsv).
# Runs the user's r_scripts unchanged:
#   run_seurat_integration(list(pbmc3k = obj)) -- scDblFinder (logNormCounts, irlba PCA, dims = 50), PercentageFeatureSet
#     ^MT-, LogNormalize, vst 2000, ScaleData regressing pct_mt, RunPCA 50; with one sample the function itself takes
#     its sample_count == 1 branch (no Harmony; 'harmony' reduction = copy of 'pca'), so no lines are mirrored.
#   run_seurat_clustering(reduction = 'pca', dims 1:30, k 20, Annoy kNN, Louvain 0.1-0.9, RunUMAP).
# FindAllMarkers with find_all_cluster_markers.R's FindAllMarkers() arguments (its defaults) at resolution 0.5.
# R reference variants (SCOPE section 6): nn.method = 'rann' on the same PCA (FindNeighbors/FindClusters with the
# arguments run_seurat_clustering uses), and RunPCA(approx = FALSE) followed by the unchanged run_seurat_clustering().
local({  # usage guard (repository copy); defines no global variables
  a <- commandArgs(TRUE)
  if (isTRUE(a[1] %in% c('-h', '--help')) || !(length(a) == 4L)) {
    cat('usage: Rscript --vanilla d1_full_r.R DATA_DIR OUT_DIR SEED R_SCRIPTS_DIR\n')
    quit(save = 'no', status = if (isTRUE(a[1] %in% c('-h', '--help'))) 0L else 2L)
  }
})
suppressPackageStartupMessages({library(Matrix); library(Seurat)})
args <- commandArgs(TRUE); data_dir <- args[1]; out <- args[2]; seed <- as.integer(args[3]); r_scripts <- args[4]
stopifnot(!dir.exists(out)); dir.create(out, recursive = TRUE)
source(file.path(r_scripts, 'run_seurat_integration.R'))
source(file.path(r_scripts, 'run_seurat_clustering.R'))
tm <- list(); tic <- function() proc.time()[['elapsed']]

# Input: Read10X (gene symbols, make.unique) + CreateSeuratObject(min.cells = 3, min.features = 200), as in D2.
t0 <- tic()
counts <- Read10X(data_dir)
base <- CreateSeuratObject(counts, project = 'pbmc3k', min.cells = 3, min.features = 200)
tm$read <- tic() - t0
writeLines(rownames(base), file.path(out, 'input_features.txt')); writeLines(colnames(base), file.path(out, 'input_cells.txt'))
rm(counts); invisible(gc())

t0 <- tic()
obj <- run_seurat_integration(list(pbmc3k = base), random_seed = seed, cpu_threads = 1L)
tm$integration_fn <- tic() - t0
stopifnot(all(colnames(obj) %in% colnames(base)), isTRUE(all.equal(unname(Embeddings(obj, "harmony")), unname(Embeddings(obj, "pca")), tolerance = 0)))
hvg <- VariableFeatures(obj); writeLines(hvg, file.path(out, 'hvg.txt'))
write.csv(obj[['RNA']][[]], file.path(out, 'hvf.csv'))
write.csv(Embeddings(obj, 'pca'), file.path(out, 'pca.csv'))

t0 <- tic()
cl <- run_seurat_clustering(obj, random_seed = seed, dims = 1:30, reduction = 'pca')
tm$clustering_fn <- tic() - t0
res <- seq(0.1, 0.9, by = 0.1)
# Variant 1: exact RANN kNN on the same PCA embedding.
set.seed(seed)
v <- FindNeighbors(obj, reduction = 'pca', dims = 1:30, k.param = 20, nn.method = 'rann',
                   graph.name = c('rann_nn', 'rann_snn'), verbose = FALSE)
v <- FindClusters(v, graph.name = 'rann_snn', resolution = res, random.seed = seed, verbose = FALSE)
# Variant 2: exact PCA (prcomp) on the same scale.data, then the unchanged run_seurat_clustering().
t0 <- tic()
set.seed(seed)
e <- RunPCA(obj, assay = 'RNA', features = hvg, npcs = 50, approx = FALSE, seed.use = seed, verbose = FALSE)
e <- run_seurat_clustering(e, random_seed = seed, dims = 1:30, reduction = 'pca')
tm$exact_variant <- tic() - t0
write.csv(Embeddings(e, 'pca'), file.path(out, 'pca_exact.csv'))

md <- cl@meta.data
clus <- data.frame(cl@meta.data[, paste0('RNA_snn_res.', res)], v@meta.data[, paste0('rann_snn_res.', res)],
                   e@meta.data[, paste0('RNA_snn_res.', res)], check.names = FALSE)
colnames(clus) <- c(paste0('RNA_snn_res.', res), paste0('rann_snn_res.', res), paste0('ex_snn_res.', res))
stopifnot(identical(rownames(md), colnames(obj)), identical(rownames(e@meta.data), colnames(obj)),
          identical(rownames(v@meta.data), colnames(obj)))
write.csv(data.frame(cell = rownames(md), pct_mt = sprintf('%.17g', md$pct_mt), doublet_score = md$doublet_score,
                     clus, check.names = FALSE), file.path(out, 'cells.csv'), row.names = FALSE)
write.csv(Embeddings(cl, 'umap'), file.path(out, 'umap.csv'))

# FindAllMarkers exactly as find_all_cluster_markers.R calls it (its defaults), on resolution 0.5.
t0 <- tic()
mk <- FindAllMarkers(cl, group.by = 'RNA_snn_res.0.5', logfc.threshold = 0.1, min.pct = 0.1, only.pos = TRUE,
                     assay = 'RNA', random.seed = 42, max.cells.per.ident = 2000, verbose = FALSE)
tm$markers <- tic() - t0
mk$p_val <- sprintf('%.17g', mk$p_val); mk$p_val_adj <- sprintf('%.17g', mk$p_val_adj)
mk$avg_log2FC <- sprintf('%.17g', mk$avg_log2FC)
write.csv(mk, file.path(out, 'markers_res0.5.csv'), row.names = FALSE)

# Stage A export: LogNormalize values for 300 fixed random cells, full scale.data (2000 x ~2.6k is small).
set.seed(7); idx <- sort(sample(ncol(obj), 300)); sc <- colnames(obj)[idx]
writeLines(sc, file.path(out, 'stageA_cells.txt'))
d <- summary(LayerData(obj, 'data')[, sc])
write.csv(data.frame(feature = rownames(obj)[d$i], cell = sc[d$j], value = sprintf('%.17g', d$x)),
          file.path(out, 'stageA_data.csv'), row.names = FALSE)
s <- LayerData(obj, 'scale.data')[hvg, ]
write.csv(format(as.data.frame(s), digits = 17), file.path(out, 'stageA_scale.csv'))

writeLines(c(paste('R', R.version$major, R.version$minor), paste('Seurat', packageVersion('Seurat')),
             paste('SeuratObject', packageVersion('SeuratObject')), paste('scDblFinder', packageVersion('scDblFinder')),
             paste('presto', packageVersion('presto')), paste('RcppAnnoy', packageVersion('RcppAnnoy')),
             paste('RANN', packageVersion('RANN')), paste('irlba', packageVersion('irlba')),
             paste('seed', seed), paste('input_cells', ncol(base)), paste('input_features', nrow(base)),
             paste('cells_retained', ncol(obj)), paste('features', nrow(obj)),
             paste('time', names(tm), round(unlist(tm), 2)),
             grep('^VmHWM', readLines('/proc/self/status'), value = TRUE)), file.path(out, 'r_session.txt'))
cat('R done seed', seed, ':', ncol(obj), 'cells\n')
