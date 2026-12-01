# SPDX-License-Identifier: GPL-3.0-or-later
# D2 full route, R side (R 4.6.2 / Seurat 6.0.1 / harmony 2.1.0 / scDblFinder 1.28.0).
# usage: Rscript --vanilla d2_full_r.R DATA_DIR OUT_DIR SEED R_SCRIPTS_DIR
# R_SCRIPTS_DIR = directory holding the user's r_scripts (run_seurat_integration.R, run_seurat_clustering.R).
# Runs the user's r_scripts unchanged: run_seurat_integration() (per-sample scDblFinder dims=50,
# merge, LogNormalize, vst 2000 per layer + consensus, ScaleData regressing pct_mt, RunPCA 50,
# HarmonyIntegration lambda=1) and run_seurat_clustering() (harmony dims 1:30, k=20, Annoy kNN,
# Louvain 0.1-0.9). Then FindAllMarkers with find_all_cluster_markers.R defaults at resolution 0.5,
# and the two R reference variants: nn.method='rann' and RunPCA(approx=FALSE).
local({  # usage guard (repository copy); defines no global variables
  a <- commandArgs(TRUE)
  if (isTRUE(a[1] %in% c('-h', '--help')) || !(length(a) == 4L)) {
    cat('usage: Rscript --vanilla d2_full_r.R DATA_DIR OUT_DIR SEED R_SCRIPTS_DIR\n')
    quit(save = 'no', status = if (isTRUE(a[1] %in% c('-h', '--help'))) 0L else 2L)
  }
})
suppressPackageStartupMessages({library(Matrix); library(Seurat)})
args <- commandArgs(TRUE); data_dir <- args[1]; out <- args[2]; seed <- as.integer(args[3]); r_scripts <- args[4]
stopifnot(!dir.exists(out)); dir.create(out, recursive = TRUE)
source(file.path(r_scripts, 'run_seurat_integration.R'))
source(file.path(r_scripts, 'run_seurat_clustering.R'))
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
writeLines(rownames(base), file.path(out, 'input_features.txt')); writeLines(colnames(base), file.path(out, 'input_cells.txt'))
# Per-sample objects with raw barcodes; run_seurat_integration's merge re-adds the ctrl_/stim_ prefix.
per_sample <- lapply(c(ctrl = 'ctrl', stim = 'stim'), function(s) {
  cells <- colnames(base)[base$stim == s]
  m <- LayerData(base, 'counts')[, cells]; colnames(m) <- sub(paste0('^', s, '_'), '', cells)
  md <- base@meta.data[cells, c('stim', 'cell_type', 'ind')]; rownames(md) <- colnames(m)
  CreateSeuratObject(m, meta.data = md, project = s)
})
rm(ctrl, stim, counts, base); invisible(gc())

t0 <- tic()
obj <- run_seurat_integration(per_sample, random_seed = seed, cpu_threads = 1L)
tm$integration <- tic() - t0
stopifnot(all(colnames(obj) %in% paste0(rep(names(per_sample), sapply(per_sample, ncol)), '_',
                                        unlist(lapply(per_sample, colnames)))))
hvg <- VariableFeatures(obj); writeLines(hvg, file.path(out, 'hvg.txt'))
write.csv(obj[['RNA']][[]], file.path(out, 'hvf.csv'))
write.csv(Embeddings(obj, 'pca'), file.path(out, 'pca.csv'))
write.csv(Embeddings(obj, 'harmony'), file.path(out, 'harmony.csv'))

t0 <- tic()
cl <- run_seurat_clustering(obj, random_seed = seed, dims = 1:30, reduction = 'harmony')
tm$clustering <- tic() - t0
res <- seq(0.1, 0.9, by = 0.1)
# Variant 1: exact RANN kNN on the same harmony embedding.
set.seed(seed)
v <- FindNeighbors(obj, reduction = 'harmony', dims = 1:30, k.param = 20, nn.method = 'rann',
                   graph.name = c('rann_nn', 'rann_snn'), verbose = FALSE)
v <- FindClusters(v, graph.name = 'rann_snn', resolution = res, random.seed = seed, verbose = FALSE)
# Variant 2: exact PCA (prcomp) on the same scale.data, then the same HarmonyIntegration call and clustering.
t0 <- tic()
set.seed(seed)
e <- RunPCA(obj, features = hvg, npcs = 50, approx = FALSE, seed.use = seed, verbose = FALSE)
e[['RNA']] <- split(e[['RNA']], f = e$sample)
e <- IntegrateLayers(e, method = HarmonyIntegration, orig.reduction = 'pca', new.reduction = 'harmony',
                     group.by = 'sample', lambda = 1, verbose = FALSE)
e[['RNA']] <- JoinLayers(e[['RNA']])
e <- FindNeighbors(e, reduction = 'harmony', dims = 1:30, k.param = 20, graph.name = c('ex_nn', 'ex_snn'), verbose = FALSE)
e <- FindClusters(e, graph.name = 'ex_snn', resolution = res, random.seed = seed, verbose = FALSE)
tm$exact_variant <- tic() - t0
write.csv(Embeddings(e, 'harmony'), file.path(out, 'harmony_exactpca.csv'))
write.csv(Embeddings(e, 'pca'), file.path(out, 'pca_exact.csv'))

md <- cl@meta.data
cols <- function(o, p) o@meta.data[, paste0(p, res), drop = FALSE]
clus <- cbind(cols(cl, 'RNA_snn_res.'), cols(v, 'rann_snn_res.'), cols(e, 'ex_snn_res.'))
stopifnot(identical(rownames(clus), colnames(obj)))
write.csv(data.frame(cell = rownames(md), sample = md$sample, stim = md$stim, cell_type = md$cell_type,
                     pct_mt = md$pct_mt, doublet_score = md$doublet_score, clus, check.names = FALSE),
          file.path(out, 'cells.csv'), row.names = FALSE)

# FindAllMarkers exactly as find_all_cluster_markers.R calls it (its defaults), on resolution 0.5.
t0 <- tic()
mk <- FindAllMarkers(cl, group.by = 'RNA_snn_res.0.5', logfc.threshold = 0.1, min.pct = 0.1, only.pos = TRUE,
                     assay = 'RNA', random.seed = 42, max.cells.per.ident = 2000, verbose = FALSE)
tm$markers <- tic() - t0
write.csv(mk, file.path(out, 'markers_res0.5.csv'), row.names = FALSE)

# Stage A export: LogNormalize values and scale.data for 300 fixed random cells.
set.seed(7); idx <- sort(sample(ncol(obj), 300)); sc <- colnames(obj)[idx]
writeLines(sc, file.path(out, 'stageA_cells.txt'))
d <- summary(LayerData(obj, 'data')[, sc])
write.csv(data.frame(feature = rownames(obj)[d$i], cell = sc[d$j], value = sprintf('%.17g', d$x)),
          file.path(out, 'stageA_data.csv'), row.names = FALSE)
s <- LayerData(obj, 'scale.data')[hvg, sc]
write.csv(format(as.data.frame(s), digits = 17), file.path(out, 'stageA_scale.csv'))

writeLines(c(paste('R', R.version$major, R.version$minor), paste('Seurat', packageVersion('Seurat')),
             paste('SeuratObject', packageVersion('SeuratObject')), paste('harmony', packageVersion('harmony')),
             paste('scDblFinder', packageVersion('scDblFinder')), paste('presto', packageVersion('presto')),
             paste('seed', seed), paste('cells_retained', ncol(obj)), paste('features', nrow(obj)),
             paste('layers_before_join', 'see hvf.csv columns'),
             paste('time', names(tm), round(unlist(tm), 1)),
             grep('^VmHWM', readLines('/proc/self/status'), value = TRUE)), file.path(out, 'r_session.txt'))
cat('R done seed', seed, ':', ncol(obj), 'cells\n')
