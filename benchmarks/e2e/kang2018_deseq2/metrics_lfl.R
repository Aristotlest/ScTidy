# SPDX-License-Identifier: GPL-3.0-or-later
# Batch 19 (copied from batch 18): scTidy native DESeq2 port (S_stim) vs R DESeq2 1.54.0 like-for-like (L_stim), same selection rule as
# paper/kang2018_repro/scripts/05_metrics.R (baseMean >= 1, finite p, qvalue < 0.05, |log2FC| > 1).
# Usage: Rscript --vanilla metrics_lfl.R <sctidy S_stim.tsv.gz> <R R_L_stim.tsv.gz> <out.tsv>
local({  # usage guard (repository copy); defines no global variables
  a <- commandArgs(TRUE)
  if (isTRUE(a[1] %in% c('-h', '--help')) || !(length(a) == 3L)) {
    cat('usage: Rscript --vanilla metrics_lfl.R <sctidy S_stim.tsv.gz> <R R_L_stim.tsv.gz> <out.tsv>\n')
    quit(save = 'no', status = if (isTRUE(a[1] %in% c('-h', '--help'))) 0L else 2L)
  }
})
args <- commandArgs(TRUE)
suppressPackageStartupMessages(library(qvalue))
rd_tsv <- function(f) read.delim(gzfile(f), check.names = FALSE, stringsAsFactors = FALSE)
a <- rd_tsv(args[1]); b <- rd_tsv(args[2])
types <- c("NK cells", "FCGR3A+ Monocytes", "Megakaryocytes", "Dendritic cells", "B cells", "CD8 T cells",
           "CD4 T cells", "CD14+ Monocytes")
key <- function(d) paste(d$cell_type, d$ensembl, sep = "|")
select_route <- function(r) {
  out <- list()
  for (ct in types) {
    d <- r[r$cell_type == ct, ]
    d <- d[is.finite(d$baseMean) & d$baseMean >= 1 & is.finite(d$pvalue), ]
    d$qvalue <- qvalue(d$pvalue)$qvalues
    out[[ct]] <- d[d$qvalue < 0.05 & abs(d$log2FoldChange) > 1, ]
  }
  do.call(rbind, out)
}
sa <- select_route(a); sb <- select_route(b)
lfl <- list()
for (ct in c(types, "ALL")) {
  wa <- if (ct == "ALL") rep(TRUE, nrow(a)) else a$cell_type == ct
  m <- match(key(a)[wa], key(b))
  x <- a$log2FoldChange[wa]; y <- b$log2FoldChange[m]; ok <- is.finite(x) & is.finite(y)
  pa <- a$pvalue[wa]; pb <- b$pvalue[m]; okp <- is.finite(pa) & is.finite(pb) & pa > 0 & pb > 0
  A <- if (ct == "ALL") key(sa) else key(sa)[sa$cell_type == ct]
  B <- if (ct == "ALL") key(sb) else key(sb)[sb$cell_type == ct]
  lfl[[length(lfl) + 1]] <- data.frame(cell_type = ct, n_de_sctidy = length(A), n_de_r = length(B),
    de_overlap = length(intersect(A, B)), de_jaccard = length(intersect(A, B)) / max(1, length(union(A, B))),
    n_tested_sctidy = sum(is.finite(pa)), n_tested_r = sum(is.finite(b$pvalue[if (ct == "ALL") TRUE else b$cell_type == ct])),
    n_lfc_both = sum(ok), lfc_pearson = cor(x[ok], y[ok]), max_abs_dlfc = max(abs(x[ok] - y[ok])),
    median_abs_dlfc = median(abs(x[ok] - y[ok])),
    max_abs_dlog10p = max(abs(log10(pa[okp]) - log10(pb[okp]))),
    median_abs_dlog10p = median(abs(log10(pa[okp]) - log10(pb[okp]))),
    basemean_max_rel = max(abs(a$baseMean[wa] / b$baseMean[m] - 1), na.rm = TRUE))
}
lfl <- do.call(rbind, lfl)
write.table(lfl, args[3], sep = "\t", quote = FALSE, row.names = FALSE)
options(width = 220); print(lfl, digits = 5)
