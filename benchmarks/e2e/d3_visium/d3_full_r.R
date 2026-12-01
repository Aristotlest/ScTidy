# SPDX-License-Identifier: GPL-3.0-or-later
# D3 full route, R side (R 4.6.2 / Seurat 6.0.1 / sctransform 0.4.3 / glmGamPoi 1.26.0 / spacexr 2.2.1).
# Visium V1_Mouse_Brain_Sagittal_Anterior (Seurat spatial vignette 'anterior1'), single slice, all matrix spots.
# usage: Rscript --vanilla d3_full_r.R VIS_DIR REF_DIR OUT_DIR SEED R_SCRIPTS_DIR
#   VIS_DIR = public-data/visium_mouse_brain_anterior (filtered h5 + extracted/spatial); REF_DIR = d3_full/reference.
#   R_SCRIPTS_DIR = directory holding the user's r_scripts (run_seurat_clustering.R, run_rctd.R).
# Steps (Seurat spatial vignette parameters; the user's r_scripts have no SCTransform script):
#   input: Load10X_Spatial(filename = filtered h5, slice = 'anterior1') -- mirrored line by line because hdf5r (needed by
#     Read10X_h5) is not installed in the reference R env: the h5 is read with rhdf5 exactly as Read10X_h5(use.names = TRUE,
#     unique.features = TRUE) does, then Read10X_Image(filter.matrix = TRUE, image.name = 'tissue_lowres_image.png'),
#     CreateSeuratObject(assay = 'Spatial'), obj[['anterior1']] <- image[Cells(obj)]. No spot QC (vignette has none).
#   SCTransform(obj, assay = 'Spatial', verbose = FALSE) with all defaults (vst.flavor = 'v2', seed.use = 1448145).
#   RunPCA(assay = 'SCT', npcs = 50 [default], seed.use = SEED) on VariableFeatures(SCT) (vignette: RunPCA(assay = 'SCT')).
#   run_seurat_clustering(assay = 'SCT', reduction = 'pca', dims = 1:30, random_seed = SEED) unchanged (k 20, Annoy kNN,
#     Louvain 0.1-0.9, RunUMAP); vignette uses dims 1:30.
#   R reference variants (SCOPE 6): nn.method = 'rann' on the same PCA; RunPCA(approx = FALSE) + run_seurat_clustering().
#   RCTD: set.seed(SEED); run_rctd(reference Seurat object, 'cell_subclass', spatial object) unchanged with its defaults
#     (mode = 'doublet', max_cores = 1, gene/fc cutoffs 0.000125/0.5/2e-4/0.75); return_type = 'both' only to export
#     rctd@results (weights = initial full fit, weights_doublet, results_df) -- fitting is unaffected.
local({  # usage guard (repository copy); defines no global variables
  a <- commandArgs(TRUE)
  if (isTRUE(a[1] %in% c('-h', '--help')) || !(length(a) == 5L)) {
    cat('usage: Rscript --vanilla d3_full_r.R VIS_DIR REF_DIR OUT_DIR SEED R_SCRIPTS_DIR\n')
    quit(save = 'no', status = if (isTRUE(a[1] %in% c('-h', '--help'))) 0L else 2L)
  }
})
suppressPackageStartupMessages({library(Matrix); library(Seurat); library(rhdf5)})
args <- commandArgs(TRUE); vis <- args[1]; refdir <- args[2]; out <- args[3]; seed <- as.integer(args[4]); r_scripts <- args[5]
stopifnot(!dir.exists(out)); dir.create(out, recursive = TRUE)
source(file.path(r_scripts, 'run_seurat_clustering.R'))
source(file.path(r_scripts, 'run_rctd.R'))
tm <- list(); tic <- function() proc.time()[['elapsed']]
f17 <- function(x) ifelse(is.na(x), 'NA', sprintf('%.17g', x))
wtab <- function(df, path) {
  o <- data.frame(row.names = rownames(df), check.names = FALSE)
  for (col in colnames(df)) { v <- df[[col]]; o[[col]] <- if (is.numeric(v)) f17(v) else as.character(v) }
  write.csv(o, path, quote = TRUE)
}
wbin <- function(m, path) { con <- file(path, 'wb'); writeBin(as.vector(m), con, size = 8); close(con) }
hwm <- function() grep('^VmHWM', readLines('/proc/self/status'), value = TRUE)

# Seurat 6.0.1 Read10X_h5(use.names = TRUE, unique.features = TRUE), via rhdf5.
read10x_h5 <- function(path) {
  rd <- function(k) h5read(path, k, bit64conversion = 'double')
  types <- as.character(rd('matrix/features/feature_type')); stopifnot(length(unique(types)) == 1L)
  features <- make.unique(names = as.character(rd('matrix/features/name')))
  m <- sparseMatrix(i = as.numeric(rd('matrix/indices')) + 1, p = as.numeric(rd('matrix/indptr')),
                    x = as.numeric(rd('matrix/data')), dims = as.numeric(rd('matrix/shape')), repr = 'C')
  rownames(m) <- features; colnames(m) <- as.character(rd('matrix/barcodes'))
  m
}

t0 <- tic()
counts <- read10x_h5(file.path(vis, 'V1_Mouse_Brain_Sagittal_Anterior_filtered_feature_bc_matrix.h5'))
image <- Read10X_Image(file.path(vis, 'extracted', 'spatial'), assay = 'Spatial', slice = 'anterior1',
                       cells = colnames(counts), filter.matrix = TRUE, image.name = 'tissue_lowres_image.png')
obj <- CreateSeuratObject(counts, assay = 'Spatial')
obj[['anterior1']] <- image[Cells(obj)]
rm(counts); invisible(gc())
tm$read <- tic() - t0
writeLines(rownames(obj), file.path(out, 'input_features.txt')); writeLines(colnames(obj), file.path(out, 'input_spots.txt'))

t0 <- tic()
obj <- SCTransform(obj, assay = 'Spatial', verbose = FALSE)
tm$sctransform <- tic() - t0
assay <- obj[['SCT']]
model <- slot(assay, 'SCTModel.list')[[1]]
ca <- slot(model, 'cell.attributes'); fa <- slot(model, 'feature.attributes')
writeLines(rownames(ca)[ca$cells_step1], file.path(out, 'sct_cells_step1.txt'))
writeLines(rownames(fa)[fa$genes_log_gmean_step1], file.path(out, 'sct_genes_step1.txt'))
writeLines(VariableFeatures(assay), file.path(out, 'sct_vf.txt'))
wtab(fa, file.path(out, 'sct_features.csv')); wtab(ca, file.path(out, 'sct_cells.csv'))
sd <- LayerData(assay, layer = 'scale.data')
writeLines(rownames(sd), file.path(out, 'sct_scale_genes.txt')); wbin(sd, file.path(out, 'sct_scale.bin'))
cn <- LayerData(assay, layer = 'counts'); writeLines(rownames(cn), file.path(out, 'sct_counts_genes.txt'))
if (seed == 1L) {
  s <- summary(cn); write.csv(data.frame(i = s$i, j = s$j, x = s$x), file.path(out, 'sct_counts.csv'), row.names = FALSE)
}
ma <- slot(model, 'arguments')
writeLines(c(capture.output(str(ma[setdiff(names(ma), c('cell_attr', 'umi'))])),
             paste('model_str', slot(model, 'model')), paste('clips_sct', paste(f17(slot(model, 'clips')$sct), collapse = ' ')),
             paste('clips_vst', paste(f17(slot(model, 'clips')$vst), collapse = ' ')),
             paste('min_variance', f17(ma$min_variance)), paste('median_umi', f17(slot(model, 'median_umi')))),
           file.path(out, 'sct_model_arguments.txt'))
rm(sd, cn); invisible(gc())

t0 <- tic()
obj <- RunPCA(obj, assay = 'SCT', npcs = 50, seed.use = seed, verbose = FALSE)
tm$pca <- tic() - t0
write.csv(Embeddings(obj, 'pca'), file.path(out, 'pca.csv'))
t0 <- tic()
cl <- run_seurat_clustering(obj, random_seed = seed, assay = 'SCT', dims = 1:30, reduction = 'pca')
tm$clustering_fn <- tic() - t0
res <- seq(0.1, 0.9, by = 0.1)
set.seed(seed)
v <- FindNeighbors(obj, reduction = 'pca', dims = 1:30, k.param = 20, nn.method = 'rann',
                   graph.name = c('rann_nn', 'rann_snn'), verbose = FALSE)
v <- FindClusters(v, graph.name = 'rann_snn', resolution = res, random.seed = seed, verbose = FALSE)
t0 <- tic()
set.seed(seed)
e <- RunPCA(obj, assay = 'SCT', npcs = 50, approx = FALSE, seed.use = seed, verbose = FALSE)
e <- run_seurat_clustering(e, random_seed = seed, assay = 'SCT', dims = 1:30, reduction = 'pca')
tm$exact_variant <- tic() - t0
write.csv(Embeddings(e, 'pca'), file.path(out, 'pca_exact.csv'))
stopifnot(identical(rownames(cl@meta.data), colnames(obj)), identical(rownames(v@meta.data), colnames(obj)),
          identical(rownames(e@meta.data), colnames(obj)))
clus <- data.frame(cl@meta.data[, paste0('SCT_snn_res.', res)], v@meta.data[, paste0('rann_snn_res.', res)],
                   e@meta.data[, paste0('SCT_snn_res.', res)], check.names = FALSE)
colnames(clus) <- c(paste0('SCT_snn_res.', res), paste0('rann_snn_res.', res), paste0('ex_snn_res.', res))
write.csv(data.frame(spot = colnames(obj), nCount_Spatial = obj$nCount_Spatial, clus, check.names = FALSE),
          file.path(out, 'spots.csv'), row.names = FALSE)
write.csv(Embeddings(cl, 'umap'), file.path(out, 'umap.csv'))
rm(v, e, cl); invisible(gc())
hwm_before_rctd <- hwm()

# RCTD reference: d3_build_reference.py output (identical file for both routes).
t0 <- tic()
rf <- file.path(refdir, 'reference.h5')
rc <- sparseMatrix(i = as.numeric(h5read(rf, 'indices')) + 1, p = as.numeric(h5read(rf, 'indptr', bit64conversion = 'double')),
                   x = as.numeric(h5read(rf, 'data')), dims = as.numeric(h5read(rf, 'shape', bit64conversion = 'double')), repr = 'C')
rownames(rc) <- as.character(h5read(rf, 'genes')); colnames(rc) <- as.character(h5read(rf, 'cells'))
lab <- read.csv(file.path(refdir, 'reference_labels.csv'), colClasses = 'character', check.names = FALSE)
stopifnot(identical(lab$sample_name, colnames(rc)))
rownames(lab) <- lab$sample_name
ref <- CreateSeuratObject(rc, meta.data = lab[, c('cell_subclass', 'cell_class', 'dissected_region')])
stopifnot(identical(rownames(ref), rownames(rc)), identical(colnames(ref), colnames(rc)))
rm(rc); invisible(gc())
tm$reference_read <- tic() - t0
t0 <- tic()
set.seed(seed)
rr <- run_rctd(ref, 'cell_subclass', obj, return_type = 'both')
tm$rctd <- tic() - t0
rctd <- rr$rctd_object
R <- rctd@results
w <- as.matrix(R$weights); wd <- as.matrix(R$weights_doublet); df <- R$results_df
stopifnot(identical(rownames(w), rownames(df)), identical(rownames(wd), rownames(df)))
write.csv(data.frame(spot = rownames(w), format(as.data.frame(w), digits = 17), check.names = FALSE),
          file.path(out, 'rctd_weights_full.csv'), row.names = FALSE)
write.csv(data.frame(spot = rownames(df), spot_class = as.character(df$spot_class), first_type = as.character(df$first_type),
                     second_type = as.character(df$second_type), first_weight = f17(wd[, 1]), second_weight = f17(wd[, 2]),
                     first_class = df$first_class, second_class = df$second_class, min_score = f17(df$min_score),
                     singlet_score = f17(df$singlet_score), conv_all = df$conv_all, conv_doublet = df$conv_doublet,
                     check.names = FALSE), file.path(out, 'rctd_doublet.csv'), row.names = FALSE)
iv <- rctd@internal_vars
writeLines(iv$gene_list_reg, file.path(out, 'rctd_gene_list_reg.txt')); writeLines(iv$gene_list_bulk, file.path(out, 'rctd_gene_list_bulk.txt'))
writeLines(rctd@cell_type_info$info[[2]], file.path(out, 'rctd_cell_types.txt'))
prof <- rctd@cell_type_info$renorm[[1]]
write.csv(format(as.data.frame(prof), digits = 17), file.path(out, 'rctd_profiles_renorm.csv'))
writeLines(c(paste('sigma', f17(iv$sigma)), paste('n_spots_fitted', nrow(w)), paste('n_types', ncol(w)),
             paste('n_reference_cells', ncol(ref)), paste('n_reg_genes', length(iv$gene_list_reg)),
             paste('n_bulk_genes', length(iv$gene_list_bulk)),
             paste('config', names(rctd@config), sapply(rctd@config, function(x) paste(x, collapse = ',')))),
           file.path(out, 'rctd_fit.txt'))
pkgs <- c('Seurat', 'SeuratObject', 'sctransform', 'glmGamPoi', 'spacexr', 'irlba', 'RcppAnnoy', 'RANN', 'Matrix', 'rhdf5', 'quadprog')
writeLines(c(paste('R', R.version$major, R.version$minor), paste(pkgs, sapply(pkgs, function(p) as.character(packageVersion(p)))),
             paste('seed', seed), paste('spots', ncol(obj)), paste('features', nrow(obj)), paste('locale', Sys.getlocale()),
             paste('Seurat.nthreads', getOption('Seurat.nthreads', 1)),
             paste('time', names(tm), round(unlist(tm), 2)), paste('before_rctd', hwm_before_rctd), hwm()),
           file.path(out, 'r_session.txt'))
writeLines(capture.output(sessionInfo()), file.path(out, 'sessionInfo.txt'))
cat('R done seed', seed, ':', ncol(obj), 'spots;', nrow(w), 'RCTD spots\n')
