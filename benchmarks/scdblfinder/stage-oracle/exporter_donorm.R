#!/usr/bin/env Rscript --vanilla
# scDblFinder 1.28.0 .defaultProcessing size branch oracle.
#
# R: doNorm <- ncol(e) <= 50000; logNormCounts(e) only when TRUE, then
# scater::calculatePCA(e, ncomponents=dims, subset_row=all, ntop=nrow(e),
# BSPARAM=IrlbaParam()) (centred, unscaled). Two deterministic genes x cells
# count matrices (50001 and 50000 columns, built from integer arithmetic that
# tests/qc/test_scdblfinder_donorm.py reproduces exactly) are passed to the
# installed .defaultProcessing. The traced branch (scDblFinder logNormCounts
# call count and calculatePCA input), PC standard deviations and the PCs of the
# first 300 cells are recorded. Read-only use of the installed packages.
# Run: Rscript --vanilla exporter_donorm.R <fixture_dir>
suppressPackageStartupMessages({library(Matrix); library(scDblFinder); library(jsonlite)})
args <- commandArgs(TRUE); out <- args[1]
dir.create(out, showWarnings = FALSE, recursive = TRUE)
stopifnot(as.character(packageVersion("scDblFinder")) == "1.28.0")
ns <- asNamespace("scDblFinder")

make_counts <- function(n, G = 40L) {
  i <- rep(seq_len(n) - 1, times = G)            # cell index, column-major over genes
  j <- rep(seq_len(G) - 1, each = n)             # gene index
  grp <- c(0, 0, 0, 0, 0, 1, 1, 1, 2, 3)[(i %% 10) + 1]
  h <- (i * 1103515245 + j * 12345 + 2531011) %% 2147483648
  u <- h / 2147483648
  base <- 1 + (j %% 3)
  boost <- ifelse(j %% 4 == grp, 2 + grp + (j %% 5), 0)
  s <- 1 + (i %% 7) / 3
  v <- floor(u * (base + boost) * s)
  keep <- v > 0
  m <- sparseMatrix(i = j[keep] + 1, j = i[keep] + 1, x = as.numeric(v[keep]), dims = c(G, n))
  colnames(m) <- paste0("c", seq_len(n) - 1); rownames(m) <- paste0("g", seq_len(G) - 1)
  m
}

CAP <- new.env()
suppressMessages(trace("logNormCounts", where = ns, print = FALSE,
                       tracer = quote(assign("n_lognorm", get("n_lognorm", CAP) + 1, CAP))))
suppressMessages(trace("calculatePCA", signature = "ANY", where = asNamespace("scater"), print = FALSE,
                       tracer = quote(assign("pca_input", x, CAP))))
res <- lapply(c(50001L, 50000L), function(n) {
  e <- make_counts(n)
  assign("n_lognorm", 0, CAP)
  set.seed(20261130)
  pca <- get(".defaultProcessing", ns)(e, dims = 10)
  inp <- get("pca_input", CAP)
  raw_input <- isTRUE(all.equal(as.matrix(inp[, 1:300]), as.matrix(e[, 1:300]), tolerance = 0)) &&
    sum(inp) == sum(e)
  sdev <- sqrt(attr(pca, "varExplained"))
  list(n_cells = n, n_genes = nrow(e), nnz = length(e@x), total = sum(e@x),
       doNorm_rule = n <= 50000, logNormCounts_calls = get("n_lognorm", CAP),
       pca_input_is_raw_counts = raw_input, sdev = sdev,
       pcs_first300 = unname(pca[1:300, , drop = FALSE]))
})
write_json(list(scDblFinder_version = as.character(packageVersion("scDblFinder")),
                scater_version = as.character(packageVersion("scater")),
                BiocSingular_version = as.character(packageVersion("BiocSingular")),
                R_version = R.version.string, dims = 10L, cases = res),
           file.path(out, "donorm_oracle.json"), auto_unbox = TRUE, digits = I(17))
cat("donorm oracle OK\n")
