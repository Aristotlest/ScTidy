# Black-box probes of autoEstCont marker filters (exported SoupX functions only).
# Usage: Rscript --vanilla probe_filters.R <capture_dir> <settings.tsv> <out.tsv>
# settings.tsv columns: id tfidf_min soup_quantile max_markers
# Output per setting: whether autoEstCont succeeded, metaData rho, and the genes of
# fit$markersUsed (which lists tf-idf-filtered markers before the soup-quantile
# filter and the maxMarkers cap, so it cannot reveal those two filters).
lib <- Sys.getenv("SCTIDY_SOUPX_RLIB"); if (nzchar(lib)) .libPaths(c(lib, .libPaths()))
suppressPackageStartupMessages({library(Matrix); library(SoupX)})
args <- commandArgs(trailingOnly = TRUE)
d <- args[1]
f <- function(x) file.path(d, x)
rd <- function(x) read.delim(f(x), stringsAsFactors = FALSE)
genes <- rd('genes.tsv')$gene; cl <- rd('cells.tsv')
tod <- as(readMM(f('tod.mtx')), 'CsparseMatrix'); dimnames(tod) <- list(genes, rd('droplets.tsv')$barcode)
sc <- estimateSoup(SoupChannel(tod, tod[, cl$barcode], calcSoupProfile = FALSE))
sc <- setClusters(sc, setNames(cl$cluster, cl$barcode))
st <- read.delim(args[2], stringsAsFactors = FALSE)
out <- list()
for (i in seq_len(nrow(st))) {
  s <- tryCatch(suppressWarnings(autoEstCont(sc, doPlot = FALSE, verbose = FALSE, forceAccept = TRUE,
                                             tfidfMin = st$tfidf_min[i],
                                             soupQuantile = st$soup_quantile[i],
                                             maxMarkers = st$max_markers[i])),
                error = function(e) NULL)
  ok <- !is.null(s)
  out[[i]] <- data.frame(id = st$id[i], ok = ok,
                         rho = if (ok) unique(s$metaData$rho)[1] else NA,
                         n_used = if (ok) nrow(s$fit$markersUsed) else NA,
                         genes = if (ok) paste(as.character(s$fit$markersUsed$gene), collapse = ',') else '')
}
write.table(do.call(rbind, out), args[3], sep = '\t', quote = FALSE, row.names = FALSE)
