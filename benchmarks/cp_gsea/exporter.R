# Oracle for fgsea_gsea.run_fgsea_gsea: clusterProfiler 4.22 GSEA() -> enrichit 0.2.7
# gsea_gson() / gsea() / gsea_multilevel_cpp (multilevel method).
# Run (R 4.6.2 / Bioc 3.24 env):
#   OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
#   "$SCTIDY_RSCRIPT" --vanilla exporter.R <fixture_dir>
# Term IDs are T01..T13 so that split()'s locale-dependent level order equals byte order.
suppressPackageStartupMessages({library(clusterProfiler); library(enrichit); library(jsonlite)})
out <- commandArgs(TRUE)[1]
dir.create(out, showWarnings = FALSE, recursive = TRUE)
fmt <- function(x) ifelse(is.na(x), "NA", sprintf("%.17g", x))

write_stats <- function(stats, name) {
  write.table(data.frame(gene = names(stats), stat = fmt(stats)), file.path(out, name),
              sep = "\t", quote = FALSE, row.names = FALSE)
}
write_t2g <- function(t2g, name) {
  write.table(t2g, file.path(out, name), sep = "\t", quote = FALSE, row.names = FALSE)
}
write_kernel <- function(res, name) {
  df <- data.frame(ID = res$ID, enrichmentScore = fmt(res$enrichmentScore), NES = fmt(res$NES),
                   pvalue = fmt(res$pvalue), setSize = res$setSize, log2err = fmt(res$log2err))
  write.table(df, file.path(out, name), sep = "\t", quote = FALSE, row.names = FALSE)
}
write_gsea <- function(res, name, warns) {
  df <- if (is.null(res)) data.frame() else as.data.frame(res)
  if (nrow(df)) {
    for (col in c("enrichmentScore", "NES", "pvalue", "p.adjust", "qvalue", "log2err")) {
      df[[col]] <- fmt(df[[col]])
    }
  }
  write.table(df, file.path(out, name), sep = "\t", quote = FALSE, row.names = FALSE)
  writeLines(if (length(warns)) warns else character(0), file.path(out, sub(".tsv$", "_warnings.txt", name)))
}
# The R seed goes first and is named rng_seed: an argument called seed_value would
# partially match GSEA()'s `seed = ...` when passed through this wrapper.
run_gsea <- function(rng_seed, ...) {
  warns <- character(0)
  set.seed(rng_seed)
  res <- withCallingHandlers(
    suppressMessages(GSEA(...)),
    warning = function(w) { warns <<- c(warns, conditionMessage(w)); invokeRestart("muffleWarning") })
  list(res = res, warns = warns, after = runif(3))
}

# --- main: 3000 genes, enriched / depleted / null sets --------------------------------
set.seed(2024)
N <- 3000
genes <- sprintf("G%04d", seq_len(N))
stats <- setNames(rnorm(N), genes)
stats <- sort(stats, decreasing = TRUE)
rk <- names(stats)
sets <- list(
  T01 = rk[sort(sample(1:80, 50))],                                  # top_strong
  T02 = c(rk[sample(1:300, 30)], rk[sample(301:N, 30)]),             # top_mid
  T03 = c(rk[sample((N - 300):N, 35)], rk[sample(1:(N - 301), 25)]), # bottom_mid
  T04 = rk[sample((N - 120):N, 40)],                                 # bottom_strong
  T05 = sample(rk, 25),                                              # null_a
  T06 = sample(rk, 120),                                             # null_b
  T07 = sample(rk, 15),                                              # null_c
  T08 = sample(rk, 25),                                              # same size as T05
  T09 = c(rk[sample(1:600, 20)], rk[sample(601:N, 40)]),             # top_weak
  T10 = sample(rk, 5),                                               # too small
  T11 = c(sample(rk, 18), "NOT_A_GENE", "ALSO_MISSING"),              # unknown IDs
  T12 = c(rk[sample(1:1000, 150)], rk[sample(1001:N, 100)]),         # big
  T13 = c(rep(rk[1:12], 2), rk[2000:2010]))                          # duplicated genes
t2g <- data.frame(term = rep(names(sets), lengths(sets)), gene = unlist(sets, use.names = FALSE))
t2n <- data.frame(term = names(sets), name = paste("Pathway", names(sets)))
write_stats(stats, "main_stats.tsv")
write_t2g(t2g, "main_t2g.tsv")
write_t2g(t2n, "main_t2n.tsv")

# --- kernel: enrichit:::gsea_multilevel_cpp with explicit seeds -------------------------
ranks <- enrichit:::scale_fgsea_ranks(stats, 1)
ranks_half <- enrichit:::scale_fgsea_ranks(stats, 0.5)
write_stats(ranks, "kernel_ranks.tsv")
write_stats(ranks_half, "kernel_ranks_half.tsv")
ksets <- lapply(sets[setdiff(names(sets), "T13")], unique)
kcall <- function(r, ...) enrichit:::gsea_multilevel_cpp(
  geneList = r, gene_sets = ksets, gene_set_names = names(ksets), minPerm = 101L, maxPerm = 100000L,
  pvalThreshold = 0.1, exponent = 1, method = "multilevel", ...)
write_kernel(kcall(ranks, eps = 0, sampleSize = 101L, seed = 42L), "kernel_eps0.tsv")
write_kernel(kcall(ranks, eps = 1e-10, sampleSize = 101L, seed = 7L), "kernel_eps10.tsv")
write_kernel(kcall(ranks_half, eps = 0, sampleSize = 51L, seed = 123456789L, nPermSimple = 500L),
             "kernel_half.tsv")
write_kernel(kcall(ranks, eps = 0, sampleSize = 101L, seed = 99L, scoreType = "pos"), "kernel_pos.tsv")
write_kernel(kcall(ranks, eps = 0, sampleSize = 101L, seed = 99L, scoreType = "neg"), "kernel_neg.tsv")

# --- end to end: clusterProfiler::GSEA (seed = FALSE draws sample.int(1e9, 1)) ---------
r <- run_gsea(6, geneList = stats, TERM2GENE = t2g, TERM2NAME = t2n, eps = 0, pvalueCutoff = 1)
write_gsea(r$res, "cp_all.tsv", r$warns); writeLines(fmt(r$after), file.path(out, "cp_all_after.txt"))
r <- run_gsea(6, geneList = stats, TERM2GENE = t2g, TERM2NAME = t2n, eps = 0, pvalueCutoff = 0.05)
write_gsea(r$res, "cp_cut.tsv", r$warns)
r <- run_gsea(11, geneList = stats, TERM2GENE = t2g, minGSSize = 15, maxGSSize = 200)
write_gsea(r$res, "cp_default.tsv", r$warns)
r <- run_gsea(3, geneList = stats, TERM2GENE = t2g, exponent = 0.5, eps = 0, pvalueCutoff = 1, seed = TRUE)
write_gsea(r$res, "cp_exp_half.tsv", r$warns)
r <- run_gsea(3, geneList = stats, TERM2GENE = t2g, eps = 0, pvalueCutoff = 1, seed = 2026L)
write_gsea(r$res, "cp_seed_int.tsv", r$warns)

# --- unbalanced: all-positive stats with ties (NA p-values, reportNA) -----------------
set.seed(77)
pstats <- sort(setNames(round(rexp(600), 1), sprintf("P%03d", 1:600)), decreasing = TRUE)
prk <- names(pstats)
psets <- list(U01 = prk[1:30], U02 = prk[571:600], U03 = sample(prk, 40), U04 = sample(prk, 30),
              U05 = c(prk[1:10], prk[591:600]))
pt2g <- data.frame(term = rep(names(psets), lengths(psets)), gene = unlist(psets, use.names = FALSE))
write_stats(pstats, "pos_stats.tsv")
write_t2g(pt2g, "pos_t2g.tsv")
pranks <- enrichit:::scale_fgsea_ranks(pstats, 1)
write_stats(pranks, "kernel_pos_ranks.tsv")
write_kernel(enrichit:::gsea_multilevel_cpp(
  geneList = pranks, gene_sets = psets, gene_set_names = names(psets), minPerm = 101L, maxPerm = 100000L,
  pvalThreshold = 0.1, exponent = 1, method = "multilevel", eps = 0, sampleSize = 101L, seed = 31L),
  "kernel_unbalanced.tsv")
r <- run_gsea(8, geneList = pstats, TERM2GENE = pt2g, eps = 0, pvalueCutoff = 1)
write_gsea(r$res, "cp_pos_dropna.tsv", r$warns)
r <- run_gsea(8, geneList = pstats, TERM2GENE = pt2g, eps = 0, pvalueCutoff = 1, reportNA = TRUE)
write_gsea(r$res, "cp_pos_reportna.tsv", r$warns)

writeLines(toJSON(list(
  R = as.character(getRversion()),
  clusterProfiler = as.character(packageVersion("clusterProfiler")),
  enrichit = as.character(packageVersion("enrichit")),
  qvalue = as.character(packageVersion("qvalue")),
  gson = as.character(packageVersion("gson")),
  compiler = system2(file.path(R.home("bin"), "R"), c("CMD", "config", "CXX"), stdout = TRUE)),
  auto_unbox = TRUE, pretty = TRUE), file.path(out, "versions.json"))
