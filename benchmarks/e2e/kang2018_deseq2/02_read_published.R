# SPDX-License-Identifier: GPL-3.0-or-later
# Read the untrusted Supplementary Table 1 xlsx with readxl only; write one long TSV.
# usage: Rscript --vanilla 02_read_published.R <xlsx> <out_tsv>
local({  # usage guard (repository copy); defines no global variables
  a <- commandArgs(TRUE)
  if (isTRUE(a[1] %in% c('-h', '--help')) || !(length(a) == 2L)) {
    cat('usage: Rscript --vanilla 02_read_published.R <xlsx> <out_tsv>\n')
    quit(save = 'no', status = if (isTRUE(a[1] %in% c('-h', '--help'))) 0L else 2L)
  }
})
args <- commandArgs(TRUE); xlsx <- args[1]; out <- args[2]
suppressPackageStartupMessages(library(readxl))
sh <- excel_sheets(xlsx); cat("SHEETS:", paste(sh, collapse = " | "), "\n")
res <- lapply(sh, function(s) {
  d <- as.data.frame(read_excel(xlsx, sheet = s, col_types = "text"))
  cat(s, nrow(d), "cols:", paste(names(d), collapse = ","), "\n")
  d$sheet <- s; d
})
cn <- Reduce(intersect, lapply(res, names)); stopifnot(length(unique(lapply(res, names))) == 1)
long <- do.call(rbind, res)
names(long)[1] <- if (names(long)[1] %in% c("...1", "")) "ensembl" else names(long)[1]
for (v in c("baseMean", "log2FoldChange", "lfcSE", "stat", "pvalue", "padj")) long[[v]] <- as.numeric(long[[v]])
write.table(long, out, sep = "\t", quote = FALSE, row.names = FALSE)
print(head(long, 3)); print(summary(long$baseMean)); print(tapply(abs(long$log2FoldChange), long$sheet, min))
print(tapply(long$padj, long$sheet, max)); cat("union", length(unique(long[[1]])), "\n")
cat("min baseMean", format(min(long$baseMean), digits = 17), "\n")
print(table(long$baseMean == 1)); print(sum(is.na(long$pvalue)))
