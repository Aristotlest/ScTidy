# Black-box probe of the autoEstCont tf-idf filter at equality (exported functions only).
# fit$markersUsed is tf-idf filtered, so membership reveals the tf-idf comparison.
# Usage: Rscript --vanilla probe_tfidf_tie.R <capture_dir>
lib <- Sys.getenv("SCTIDY_SOUPX_RLIB"); if (nzchar(lib)) .libPaths(c(lib, .libPaths()))
suppressPackageStartupMessages({library(Matrix); library(SoupX)})
d <- commandArgs(trailingOnly = TRUE)[1]
f <- function(x) file.path(d, x)
rd <- function(x) read.delim(f(x), stringsAsFactors = FALSE)
genes <- rd('genes.tsv')$gene; cl <- rd('cells.tsv')
tod <- as(readMM(f('tod.mtx')), 'CsparseMatrix'); dimnames(tod) <- list(genes, rd('droplets.tsv')$barcode)
toc <- tod[, cl$barcode]
sc <- estimateSoup(SoupChannel(tod, toc, calcSoupProfile = FALSE))
sc <- setClusters(sc, setNames(cl$cluster, cl$barcode))
used <- function(...) {
  s <- tryCatch(suppressWarnings(autoEstCont(sc, doPlot = FALSE, verbose = FALSE,
                                             forceAccept = TRUE, ...)),
                error = function(e) NULL)
  if (is.null(s)) character(0) else as.character(s$fit$markersUsed$gene)
}
qm <- quickMarkers(toc, cl$cluster, N = Inf, FDR = 0.01, expressCut = 0.9)
base <- used(tfidfMin = 0.5, soupQuantile = 0.5)
cat('BASE n', length(base), '\n')
g <- base[length(base)]; t <- max(qm$tfidf[qm$gene == g])
cat('TFIDF gene', g, 'tfidf', format(t, digits = 17), '\n')
cat('at_t', g %in% used(tfidfMin = t, soupQuantile = 0.5), '\n')
cat('above_t', g %in% used(tfidfMin = t + 1e-12, soupQuantile = 0.5), '\n')
cat('below_t', g %in% used(tfidfMin = t - 1e-12, soupQuantile = 0.5), '\n')
