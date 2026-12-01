# SPDX-License-Identifier: GPL-3.0-or-later
# Step 1 (forensic) + step 3 R like-for-like: DESeq2 on the shared pseudobulk table.
# Usage: Rscript --vanilla 03_r_deseq2.R <data_dir> <out_dir>
# Configs:
#   F_stim_bpF / F_stim_bpT / F_indstim_bpF / F_indstim_bpT : design x betaPrior, default (ratio) size factors,
#       no prefilter, results() defaults (Cook cutoff, independent filtering, alpha 0.1).
#   L_<design> : like-for-like with ScTidy run_pseudobulk_de(method='pydeseq2', min_count=1, min_samples=1,
#       alpha=0.1): sfType='poscounts', genes with >=1 count in >=1 sample, betaPrior=FALSE, Cook + independent
#       filtering, alpha 0.1.
#   E_<design> : like-for-like with ScTidy method='edger_qlf', min_count=1: filterByExpr(design, min.count=1),
#       keep.lib.sizes=FALSE, TMM, glmQLFit(legacy=FALSE, robust=FALSE), glmQLFTest on the stim coefficient.
local({  # usage guard (repository copy); defines no global variables
  a <- commandArgs(TRUE)
  if (isTRUE(a[1] %in% c('-h', '--help')) || !(length(a) == 2L)) {
    cat('usage: Rscript --vanilla 03_r_deseq2.R <data_dir> <out_dir>\n')
    quit(save = 'no', status = if (isTRUE(a[1] %in% c('-h', '--help'))) 0L else 2L)
  }
})
args <- commandArgs(TRUE); dd <- args[1]; od <- args[2]
t0 <- Sys.time()
suppressPackageStartupMessages({library(DESeq2); library(edgeR)})
cnt <- read.delim(gzfile(file.path(dd, "pseudobulk_counts.tsv.gz")), check.names = FALSE, row.names = 1)
smp <- read.delim(file.path(dd, "pseudobulk_samples.tsv"), colClasses = "character")
stopifnot(identical(colnames(cnt), smp$column))
cnt <- as.matrix(cnt); storage.mode(cnt) <- "integer"
types <- unique(smp$cell_type)
designs <- list(stim = ~ stim, indstim = ~ ind + stim)

run_deseq <- function(m, cd, design, betaPrior, sfType, prefilter) {
  if (prefilter) m <- m[rowSums(m >= 1) >= 1, , drop = FALSE]
  dds <- DESeqDataSetFromMatrix(m, cd, design)
  dds <- estimateSizeFactors(dds, type = sfType)
  dds <- DESeq(dds, betaPrior = betaPrior, quiet = TRUE)
  r <- results(dds, contrast = c("stim", "stim", "ctrl"), alpha = 0.1)
  data.frame(ensembl = rownames(r), baseMean = r$baseMean, log2FoldChange = r$log2FoldChange,
             lfcSE = r$lfcSE, stat = r$stat, pvalue = r$pvalue, padj = r$padj, stringsAsFactors = FALSE)
}
run_edger <- function(m, cd, design) {
  X <- model.matrix(design, cd)
  y <- DGEList(m)
  keep <- filterByExpr(y, design = X, min.count = 1)
  y <- y[keep, , keep.lib.sizes = FALSE]
  y <- normLibSizes(y, method = "TMM")
  fit <- glmQLFit(y, X, legacy = FALSE, robust = FALSE)
  tt <- glmQLFTest(fit, coef = "stimstim")$table
  eff <- y$samples$lib.size * y$samples$norm.factors
  sc <- eff / exp(mean(log(eff)))
  data.frame(ensembl = rownames(tt), baseMean = rowMeans(sweep(y$counts, 2, sc, "/")),
             log2FoldChange = tt$logFC, lfcSE = NA_real_, stat = tt$F, pvalue = tt$PValue,
             padj = p.adjust(tt$PValue, "BH"), stringsAsFactors = FALSE)
}

configs <- list()
for (dn in names(designs)) for (bp in c(FALSE, TRUE))
  configs[[sprintf("F_%s_bp%s", dn, substr(as.character(bp), 1, 1))]] <-
    list(kind = "deseq", design = designs[[dn]], bp = bp, sf = "ratio", pre = FALSE)
for (dn in names(designs)) {
  configs[[sprintf("L_%s", dn)]] <- list(kind = "deseq", design = designs[[dn]], bp = FALSE, sf = "poscounts", pre = TRUE)
  configs[[sprintf("E_%s", dn)]] <- list(kind = "edger", design = designs[[dn]])
}

sf_log <- list()
for (cf in names(configs)) {
  c0 <- configs[[cf]]; tc <- Sys.time(); out <- list()
  for (ct in types) {
    s <- smp[smp$cell_type == ct, ]
    cd <- data.frame(ind = factor(s$ind), stim = factor(s$stim, levels = c("ctrl", "stim")), row.names = s$column)
    m <- cnt[, s$column]
    r <- if (c0$kind == "deseq") suppressMessages(run_deseq(m, cd, c0$design, c0$bp, c0$sf, c0$pre)) else run_edger(m, cd, c0$design)
    r$cell_type <- ct; out[[ct]] <- r
  }
  res <- do.call(rbind, out)
  write.table(res, gzfile(file.path(od, sprintf("R_%s.tsv.gz", cf))), sep = "\t", quote = FALSE, row.names = FALSE)
  cat(cf, "rows", nrow(res), "secs", round(as.numeric(difftime(Sys.time(), tc, units = "secs")), 1), "\n")
}
cat("PEAK_RSS_KB", sub("\\D+", "", grep("VmHWM", readLines("/proc/self/status"), value = TRUE)), "\n")
cat("WALL_S", round(as.numeric(difftime(Sys.time(), t0, units = "secs")), 1), "\n")
writeLines(capture.output(sessionInfo()), file.path(od, "R_sessionInfo.txt"))
