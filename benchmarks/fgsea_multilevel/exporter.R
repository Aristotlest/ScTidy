# Oracle for fgsea_gsea: fgsea::fgseaMultilevel (fgsea 1.40) and its C++ kernels after set.seed().
# Run (R 4.6.2 / Bioc 3.24 env):
#   OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
#   "$SCTIDY_RSCRIPT" --vanilla exporter.R <fixture_dir>
# The cp_all/cp_cut tables (clusterProfiler::GSEA) are not written here: clusterProfiler 4.22
# routes GSEA() to enrichit, which has its own exporter.
suppressPackageStartupMessages({library(fgsea); library(jsonlite)})
out <- commandArgs(TRUE)[1]
dir.create(out, showWarnings = FALSE, recursive = TRUE)
fmt <- function(x) ifelse(is.na(x), "NA", sprintf("%.17g", x))

write_stats <- function(stats, name) {
  write.table(data.frame(gene = names(stats), stat = fmt(stats)), file.path(out, name),
              sep = "\t", quote = FALSE, row.names = FALSE)
}
write_sets <- function(sets, name) {
  long <- data.frame(term = rep(names(sets), lengths(sets)), gene = unlist(sets, use.names = FALSE))
  write.table(long, file.path(out, name), sep = "\t", quote = FALSE, row.names = FALSE)
}
write_fgsea <- function(res, name) {
  df <- data.frame(pathway = res$pathway, pval = fmt(res$pval), padj = fmt(res$padj),
                   log2err = fmt(res$log2err), ES = fmt(res$ES), NES = fmt(res$NES),
                   size = res$size, leadingEdge = vapply(res$leadingEdge, paste, "", collapse = "/"))
  write.table(df, file.path(out, name), sep = "\t", quote = FALSE, row.names = FALSE)
}
after <- function(name) writeLines(fmt(runif(3)), file.path(out, name))

# --- main: 3000 genes, enriched / depleted / null sets --------------------------------
set.seed(2024)
N <- 3000
genes <- sprintf("G%04d", seq_len(N))
stats <- setNames(rnorm(N), genes)
stats <- sort(stats, decreasing = TRUE)
rk <- names(stats)
sets <- list(
  top_strong  = rk[sort(sample(1:80, 50))],
  top_mid     = c(rk[sample(1:300, 30)], rk[sample(301:N, 30)]),
  bottom_mid  = c(rk[sample((N - 300):N, 35)], rk[sample(1:(N - 301), 25)]),
  bottom_strong = rk[sample((N - 120):N, 40)],
  null_a      = sample(rk, 25),
  null_b      = sample(rk, 120),
  null_c      = sample(rk, 15),
  same_size1  = sample(rk, 25),
  top_weak    = c(rk[sample(1:600, 20)], rk[sample(601:N, 40)]),
  too_small   = sample(rk, 5),
  with_unknown = c(sample(rk, 18), "NOT_A_GENE", "ALSO_MISSING"),
  big         = c(rk[sample(1:1000, 150)], rk[sample(1001:N, 100)]),
  dup_genes   = c(rep(rk[1:12], 2), rk[2000:2010]))
write_stats(stats, "main_stats.tsv")
write_sets(sets, "main_sets.tsv")
set.seed(1)
res <- suppressWarnings(fgseaMultilevel(sets, stats, minSize = 10, maxSize = 500, eps = 0))
write_fgsea(res, "main_fgsea.tsv")
after("main_after.txt")

# default eps (1e-50) and gseaParam = 0.5 on the same data
set.seed(5)
res <- suppressWarnings(fgseaMultilevel(sets, stats, minSize = 10, maxSize = 500, gseaParam = 0.5))
write_fgsea(res, "param_fgsea.tsv")

# --- single pathway: R-level permutation branch (toKeepLength == 1) --------------------
set.seed(3)
res <- suppressWarnings(fgseaMultilevel(sets["top_mid"], stats, minSize = 10, maxSize = 500, eps = 0))
write_fgsea(res, "single_fgsea.tsv")
after("single_after.txt")

# --- small universe: k >= n/2 (Floyd + shuffle), ties and zero statistics -----------------
set.seed(77)
n2 <- 50
s2 <- round(rnorm(n2), 1)
s2[c(5, 17, 33)] <- 0
names(s2) <- sprintf("S%02d", seq_len(n2))
s2 <- sort(s2, decreasing = TRUE)
r2 <- names(s2)
sets2 <- list(a = r2[sort(sample(1:20, 12))], b = sample(r2, 30), c = sample(r2, 36),
              d = c(r2[1:10], r2[45:50]), e = sample(r2, 26))
write_stats(s2, "small_stats.tsv")
write_sets(sets2, "small_sets.tsv")
set.seed(4)
res <- suppressWarnings(fgseaMultilevel(sets2, s2, minSize = 10, maxSize = 49, eps = 0))
write_fgsea(res, "small_fgsea.tsv")

# --- C++ kernels ---------------------------------------------------------------------
pp <- fgsea:::preparePathwaysAndStats(sets, stats, 10, 500, 1, "std")
scores <- sapply(pp$filtered, function(p) fgsea::calcGseaStat(pp$stats, p))
batch <- fgsea:::calcGseaStatCumulativeBatch(pp$stats, 1, scores, pp$sizes, 50L, 777L, "std")
write.table(data.frame(size = pp$sizes, score = fmt(scores), lapply(batch, fmt)),
            file.path(out, "kernel_batch_main.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
pp2 <- fgsea:::preparePathwaysAndStats(sets2, s2, 10, 49, 1, "std")
scores2 <- sapply(pp2$filtered, function(p) fgsea::calcGseaStat(pp2$stats, p))
batch2 <- fgsea:::calcGseaStatCumulativeBatch(pp2$stats, 1, scores2, pp2$sizes, 200L, 31L, "std")
write.table(data.frame(size = pp2$sizes, score = fmt(scores2), lapply(batch2, fmt)),
            file.path(out, "kernel_batch_small.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
cum <- fgsea:::calcGseaStatCumulative(pp$stats, c(17L, 3L, 2500L, 40L, 999L, 1L, 2999L), 1, "std")
writeLines(fmt(cum), file.path(out, "kernel_cumulative.txt"))
ml <- list()
for (sg in c(FALSE, TRUE)) {
  r <- fgsea:::fgseaMultilevelCpp(c(0.45, -0.38, 0.62, 0.2), pp$stats, 40L, 101L, 999L, 0, sg)
  ml[[length(ml) + 1]] <- data.frame(sign = sg, cppMPval = fmt(r$cppMPval), cppIsCpGeHalf = r$cppIsCpGeHalf,
                                     log2err = fmt(r$log2err))
}
r <- fgsea:::fgseaMultilevelCpp(c(0.5, -0.5), pp2$stats, 30L, 101L, 12345L, 1e-3, FALSE)
ml[[length(ml) + 1]] <- data.frame(sign = NA, cppMPval = fmt(r$cppMPval), cppIsCpGeHalf = r$cppIsCpGeHalf,
                                   log2err = fmt(r$log2err))
write.table(do.call(rbind, ml), file.path(out, "kernel_multilevel.tsv"), sep = "\t",
            quote = FALSE, row.names = FALSE)

writeLines(toJSON(list(fgsea = as.character(packageVersion("fgsea")),
                       BiocParallel = as.character(packageVersion("BiocParallel")),
                       R = R.version.string), auto_unbox = TRUE),
           file.path(out, "versions.json"))
