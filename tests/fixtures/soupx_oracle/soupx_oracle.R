# Black-box SoupX oracle: calls exported SoupX functions only, on synthetic inputs
# written by tests/test_ambient_rna_soupx_r_oracle.py.  Usage: Rscript --vanilla soupx_oracle.R <capture_dir> <n_round>
lib <- Sys.getenv("SCTIDY_SOUPX_RLIB"); if (nzchar(lib)) .libPaths(c(lib, .libPaths()))
suppressPackageStartupMessages({library(Matrix); library(SoupX)})
args <- commandArgs(trailingOnly = TRUE)
d <- args[1]
n_round <- as.integer(args[2])
f <- function(x) file.path(d, x)
rd <- function(x) read.delim(f(x), header = TRUE, stringsAsFactors = FALSE, check.names = FALSE)
genes <- rd('genes.tsv')$gene
droplets <- rd('droplets.tsv')$barcode
cl <- rd('cells.tsv')
tod <- as(readMM(f('tod.mtx')), 'CsparseMatrix'); dimnames(tod) <- list(genes, droplets)
toc <- tod[, cl$barcode, drop = FALSE]
wt <- function(x, name) write.table(x, f(name), sep = '\t', quote = FALSE, row.names = TRUE,
                                    col.names = NA)
info <- list(soupx = as.character(packageVersion('SoupX')), r = R.version.string)

# O1: profile from estimateSoup with an explicit soup range.
u <- as.numeric(readLines(f('soup_upper.txt')))
sc <- SoupChannel(tod, toc, calcSoupProfile = FALSE)
sc <- estimateSoup(sc, soupRange = c(0, u), keepDroplets = FALSE)
wt(sc$soupProfile[, c('est', 'counts')], 'r_profile.tsv')

# O2: known-negative estimate with the estimateSoup profile.
if (file.exists(f('mask.tsv'))) {
  sets <- rd('sets.tsv')
  gl <- split(sets$gene, factor(sets$set, levels = unique(sets$set)))
  mm <- rd('mask.tsv')[, -1, drop = FALSE]
  m <- matrix(toupper(as.character(unlist(mm))) == 'TRUE', nrow = nrow(mm))
  rownames(m) <- cl$barcode; colnames(m) <- names(gl)
  s2 <- calculateContaminationFraction(sc, gl, useToEst = m, verbose = FALSE, forceAccept = TRUE)
  writeLines(format(unique(s2$metaData$rho), digits = 17), f('r_manual_rho.txt'))
}

# O3/O4: subtraction with the injected (Python) profile and per-cell rho.
prof <- rd('profile.tsv'); rownames(prof) <- prof[[1]]; prof <- prof[genes, c('est', 'counts')]
s3 <- setSoupProfile(SoupChannel(tod, toc, calcSoupProfile = FALSE), prof)
rho <- setNames(cl$rho, cl$barcode)
s3 <- setContaminationFraction(s3, rho, forceAccept = TRUE)
out <- adjustCounts(s3, clusters = FALSE, method = 'subtraction', verbose = 0)
writeMM(as(out[genes, cl$barcode], 'CsparseMatrix'), f('r_cell.mtx'))
clusters <- setNames(cl$cluster, cl$barcode)
out <- adjustCounts(s3, clusters = clusters, method = 'subtraction', verbose = 0)
writeMM(as(out[genes, cl$barcode], 'CsparseMatrix'), f('r_cluster.mtx'))

# O7: stochastic rounding, distributional comparison only.
if (n_round > 0) {
  acc <- NULL; ok_int <- TRUE; ok_bounds <- TRUE
  for (s in seq_len(n_round)) {
    set.seed(s)
    o <- adjustCounts(s3, clusters = FALSE, roundToInt = TRUE, verbose = 0)[genes, cl$barcode]
    o <- as(o, 'CsparseMatrix')
    ok_int <- ok_int && all(o@x == round(o@x))
    ok_bounds <- ok_bounds && all(o@x >= 0) && all((toc - o)@x >= -1e-9)
    acc <- if (is.null(acc)) o else acc + o
  }
  writeMM(as(acc / n_round, 'CsparseMatrix'), f('r_round_mean.mtx'))
  writeLines(c(as.character(ok_int), as.character(ok_bounds)), f('r_round_checks.txt'))
}

# O5/O6: markers and automatic estimate (only when the capture has >= 2 clusters).
if (length(unique(cl$cluster)) >= 2 && file.exists(f('auto.txt'))) {
  qm <- quickMarkers(toc, cl$cluster, N = Inf, FDR = 0.01, expressCut = 0.9)
  wt(qm, 'r_quickmarkers.tsv')
  s6 <- setClusters(sc, clusters)
  s6 <- autoEstCont(s6, doPlot = FALSE, verbose = FALSE, forceAccept = TRUE)
  writeLines(format(unique(s6$metaData$rho), digits = 17), f('r_auto_rho.txt'))
  writeLines(names(s6$fit), f('r_auto_fit_names.txt'))
}
writeLines(unlist(info), f('r_versions.txt'))
