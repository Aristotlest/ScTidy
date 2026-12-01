#!/usr/bin/env Rscript --vanilla
# =====================================================================
# Pipeline-stage oracle for scDblFinder 1.28.0 (random mode, clusters=NULL,
# the call pattern of run_seurat_integration.R).
#
# READ-ONLY instrumentation: base::trace() hooks installed functions in
# memory; no package file is edited. One native scDblFinder() run on a FIXED
# synthetic matrix (set.seed only builds the matrix) records the intermediates
# that feed each stage, so the Python stages can be driven with R's own inputs:
#
#   selFeatures (random + explicit clusters)  -> selected feature order
#   getArtificialDoublets                     -> artificial counts
#   .defaultProcessing                        -> logNormCounts(e), PCA
#   .evaluateKNN                              -> kNN feature table
#   .xgbtrain (entry)                         -> training rows, start scores,
#                                                dbr.importance per iteration
#   .optimThreshold (entry/exit)              -> dbr, dbr.sd, stringency,
#                                                importance, include, threshold
#   returnType = "table"                      -> final per-cell table
#
# The run must exclude cells from training in every iteration and must not
# hit the "training iteration failed" fallback (preds[-w, ] with empty w);
# either condition stops the export.
# Output dir = arg 1.
# =====================================================================
suppressPackageStartupMessages({
  library(Matrix); library(scDblFinder); library(SingleCellExperiment); library(jsonlite)
})
args <- commandArgs(TRUE)
outdir <- if (length(args) >= 1) args[1] else "."
dir.create(outdir, showWarnings = FALSE, recursive = TRUE)
stopifnot(as.character(packageVersion("scDblFinder")) == "1.28.0")
ns <- asNamespace("scDblFinder")
js <- function(v, p) write_json(v, p, auto_unbox = TRUE, digits = I(17), null = "null", na = "null")
gzcsv <- function(df, name) {
  con <- gzfile(file.path(outdir, name), "w"); on.exit(close(con))
  write.csv(df, con, row.names = FALSE)
}

# ---- fixed synthetic input: 3 cell types, 10% planted heterotypic doublets ----
set.seed(20261127)
n_genes <- 400L; n_per <- 60L; n_dbl <- 20L
base <- rgamma(n_genes, shape = 0.6, rate = 0.4)
prof <- sapply(1:3, function(k) {
  m <- base; up <- sample(n_genes, 40); m[up] <- m[up] * runif(40, 4, 10); m
})
cl_true <- rep(c("A", "B", "C"), each = n_per)
lib <- rlnorm(length(cl_true), log(1.0), 0.35)
singlets <- sapply(seq_along(cl_true), function(i) rpois(n_genes, prof[, match(cl_true[i], c("A", "B", "C"))] * lib[i]))
pa <- sample(which(cl_true == "A"), n_dbl / 2, TRUE); pb <- sample(which(cl_true != "A"), n_dbl / 2, TRUE)
pc <- sample(which(cl_true == "B"), n_dbl / 2, TRUE); pd <- sample(which(cl_true == "C"), n_dbl / 2, TRUE)
doublets <- singlets[, c(pa, pc)] + singlets[, c(pb, pd)]
counts <- cbind(singlets, doublets)
storage.mode(counts) <- "integer"
cells <- sprintf("cell%03d", seq_len(ncol(counts)))
dimnames(counts) <- list(sprintf("g%03d", seq_len(n_genes)), cells)
truth <- c(rep("singlet", ncol(singlets)), rep("doublet", n_dbl))
clusters <- c(cl_true, ifelse(seq_len(n_dbl) <= n_dbl / 2, "A", "B"))
sce <- SingleCellExperiment(list(counts = as(counts, "CsparseMatrix")))

nfeat <- 100L; nart <- 300L; dbr <- 0.1; dims <- 20L

sel_random <- selFeatures(sce, NULL, nfeatures = nfeat)
sel_cluster <- selFeatures(sce, factor(clusters), nfeatures = nfeat)

CAP <- new.env(parent = emptyenv())
CAP$xgb <- list(); CAP$thr <- list()
assign(".CAP", CAP, envir = .GlobalEnv)
hooks <- c("getArtificialDoublets", ".defaultProcessing", ".evaluateKNN", ".xgbtrain", ".optimThreshold")
on.exit(for (fn in hooks) try(untrace(fn, where = ns), silent = TRUE), add = TRUE)

trace("getArtificialDoublets", where = ns, print = FALSE, exit = quote({
  cap <- get(".CAP", envir = .GlobalEnv); cap$art <- returnValue()$counts
}))
trace(".defaultProcessing", where = ns, print = FALSE, exit = quote({
  cap <- get(".CAP", envir = .GlobalEnv); cap$norm <- e; cap$pca <- returnValue()
}))
trace(".evaluateKNN", where = ns, print = FALSE, exit = quote({
  cap <- get(".CAP", envir = .GlobalEnv); cap$knn_d <- returnValue()$d; cap$k <- k
}))
trace(".xgbtrain", where = ns, print = FALSE, tracer = quote({
  cap <- get(".CAP", envir = .GlobalEnv)
  dd <- dynGet("d")
  cap$xgb[[length(cap$xgb) + 1L]] <- list(
    train_rows = row.names(d2), start_score = as.numeric(dd$score),
    dbr_importance = dynGet("dbr.importance"), nrounds = nrounds, eta = eta,
    subsample = subsample, max_depth = max_depth)
}))
trace(".optimThreshold", where = ns, print = FALSE, tracer = quote({
  cap <- get(".CAP", envir = .GlobalEnv)
  cap$thr[[length(cap$thr) + 1L]] <- list(
    dbr = dbr, dbr_sd = dbr.sd, stringency = stringency, dbr_importance = dbr.importance,
    score = as.numeric(d$score), include = as.logical(d$include.in.training),
    type = as.character(d$type), src = as.character(d$src))
}), exit = quote({
  cap <- get(".CAP", envir = .GlobalEnv)
  cap$thr[[length(cap$thr)]]$threshold <- returnValue()
}))

warns <- character()
set.seed(42)
tbl <- withCallingHandlers(
  scDblFinder(sce, clusters = NULL, dbr = dbr, nfeatures = nfeat, artificialDoublets = nart,
              dims = dims, returnType = "table", verbose = FALSE),
  warning = function(w) { warns <<- c(warns, conditionMessage(w)); invokeRestart("muffleWarning") })
if (any(grepl("training iteration failed", warns))) stop("training fallback hit: ", paste(warns, collapse = " | "))

nreal <- ncol(counts)
n_iter <- length(CAP$xgb)
stopifnot(n_iter == 3L, length(CAP$thr) == n_iter + 1L)
for (it in CAP$xgb) if (length(it$train_rows) >= nrow(tbl)) stop("an iteration excluded no cells")
stopifnot(identical(row.names(tbl)[seq_len(nreal)], cells))

# ---- write fixture ----
gzcsv(data.frame(gene = rownames(counts), as.data.frame(as.matrix(counts))), "pipeline_counts.csv.gz")
art <- as.matrix(CAP$art)
gzcsv(data.frame(gene = rownames(art), as.data.frame(art), check.names = FALSE), "pipeline_artificial.csv.gz")
nm <- as(CAP$norm, "TsparseMatrix")
gzcsv(data.frame(i = nm@i, j = nm@j, x = sprintf("%.17g", nm@x)), "pipeline_lognorm.csv.gz")
gzcsv(data.frame(cell = rownames(CAP$pca), apply(CAP$pca, 2, function(v) sprintf("%.17g", v))), "pipeline_pca.csv.gz")
kd <- CAP$knn_d
kcols <- c("weighted", "distanceToNearest", "distanceToNearestDoublet", "distanceToNearestReal",
           "nearestClass", grep("^ratio\\.k", colnames(kd), value = TRUE))
gzcsv(data.frame(cell = rownames(kd), lapply(kd[, kcols], function(v) sprintf("%.17g", v)), check.names = FALSE),
      "pipeline_knn.csv.gz")
tcols <- c("type", "src", "score", "class", "include.in.training", "cxds_score", "lsizes", "nfeatures", "nAbove2")
tt <- as.data.frame(tbl)[, tcols]
tt$score <- sprintf("%.17g", tt$score); tt$cxds_score <- sprintf("%.17g", tt$cxds_score)
gzcsv(data.frame(cell = rownames(tbl), tt, check.names = FALSE), "pipeline_table.csv.gz")
js(list(
  scDblFinder_version = as.character(packageVersion("scDblFinder")),
  xgboost_version = as.character(packageVersion("xgboost")),
  BiocNeighbors_version = as.character(packageVersion("BiocNeighbors")),
  R_version = R.version.string, nreal = nreal, nfeatures = nfeat, artificialDoublets = nart,
  n_artificial = ncol(art), dbr = dbr, dims = dims, k = CAP$k, truth = truth, clusters = clusters,
  features_used = rownames(art), sel_random = sel_random, sel_cluster = sel_cluster,
  threshold = metadata(tbl)$scDblFinder.threshold, warnings = warns,
  iterations = CAP$xgb, thresholds = CAP$thr
), file.path(outdir, "pipeline_oracle.json"))
cat("pipeline oracle OK:", n_iter, "iterations, excluded:",
    paste(nrow(tbl) - vapply(CAP$xgb, function(i) length(i$train_rows), 1L), collapse = ","), "\n")
