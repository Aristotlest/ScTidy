# SPDX-License-Identifier: GPL-3.0-or-later
# Steps 1 (agreement table), 2 (selection rule) and 4 (metrics) for every route output.
# Usage: Rscript --vanilla 05_metrics.R <repro_dir> <best_R_config e.g. F_stim_bpF> [out_subdir, default "out"]
local({  # usage guard (repository copy); defines no global variables
  a <- commandArgs(TRUE)
  if (isTRUE(a[1] %in% c('-h', '--help')) || !(length(a) == 2L || length(a) == 3L)) {
    cat('usage: Rscript --vanilla 05_metrics.R <repro_dir> <best_R_config> [out_subdir]\n')
    quit(save = 'no', status = if (isTRUE(a[1] %in% c('-h', '--help'))) 0L else 2L)
  }
})
args <- commandArgs(TRUE); rd <- args[1]; best <- args[2]; osd <- if (length(args) > 2) args[3] else "out"
suppressPackageStartupMessages({library(qvalue); library(jsonlite)})
sheet2ct <- c(nk = "NK cells", "cd16 mono" = "FCGR3A+ Monocytes", megakaryocyte = "Megakaryocytes",
              dc = "Dendritic cells", cd19 = "B cells", cd8 = "CD8 T cells", cd4 = "CD4 T cells",
              cd14 = "CD14+ Monocytes")
pub <- read.delim(file.path(rd, "data/published/published_DE_long.tsv"), check.names = FALSE, colClasses = c(sheet = "character"))
names(pub)[1] <- "ensembl"; pub$cell_type <- unname(sheet2ct[pub$sheet]); stopifnot(!anyNA(pub$cell_type))
types <- unname(sheet2ct)
rd_tsv <- function(f) read.delim(gzfile(f), check.names = FALSE, stringsAsFactors = FALSE)
routes <- list()
for (f in list.files(file.path(rd, osd, "r"), "^R_.*\\.tsv\\.gz$", full.names = TRUE))
  routes[[sub("^R_(.*)\\.tsv\\.gz$", "\\1", basename(f))]] <- rd_tsv(f)
for (f in list.files(file.path(rd, osd, "sctidy"), "\\.tsv\\.gz$", full.names = TRUE))
  routes[[sub("\\.tsv\\.gz$", "", basename(f))]] <- rd_tsv(f)
key <- function(d) paste(d$cell_type, d$ensembl, sep = "|")

## ---- step 1: agreement with published rows (all routes, informative for R forensic configs)
agree_one <- function(x, y, logp = FALSE) {
  ok <- is.finite(x) & is.finite(y); x <- x[ok]; y <- y[ok]
  if (logp) { x <- -log10(pmax(x, 1e-300)); y <- -log10(pmax(y, 1e-300)) }
  d <- abs(x - y); c(n = length(x), max_abs = max(d), median_abs = median(d),
    max_rel = max(d / pmax(abs(y), 1e-300)), median_rel = median(d / pmax(abs(y), 1e-300)), pearson = cor(x, y))
}
agree <- list()
for (rn in names(routes)) {
  r <- routes[[rn]]; m <- match(key(pub), key(r))
  for (ct in c(types, "ALL")) {
    w <- if (ct == "ALL") rep(TRUE, nrow(pub)) else pub$cell_type == ct
    for (v in c("baseMean", "log2FoldChange", "stat", "pvalue")) {
      a <- agree_one(r[[v]][m][w], pub[[v]][w]); al <- if (v == "pvalue") agree_one(r[[v]][m][w], pub[[v]][w], TRUE) else NULL
      agree[[length(agree) + 1]] <- data.frame(route = rn, cell_type = ct, variable = v, n_pub = sum(w),
        n_missing_in_route = sum(is.na(m[w]) | !is.finite(r[[v]][m][w])), t(a))
      if (!is.null(al)) agree[[length(agree) + 1]] <- data.frame(route = rn, cell_type = ct, variable = "neglog10_pvalue",
        n_pub = sum(w), n_missing_in_route = sum(is.na(m[w]) | !is.finite(r[[v]][m][w])), t(al))
    }
  }
}
agree <- do.call(rbind, agree); rownames(agree) <- NULL
write.table(agree, file.path(rd, osd, "agreement_with_published.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)

## ---- step 2: identical selection rule
select_route <- function(r, op = ">=") {
  out <- list(); info <- list()
  for (ct in types) {
    d <- r[r$cell_type == ct, ]
    keep <- is.finite(d$baseMean) & (if (op == ">=") d$baseMean >= 1 else d$baseMean > 1) & is.finite(d$pvalue)
    d <- d[keep, ]
    q <- tryCatch(qvalue(d$pvalue), error = function(e) e)
    if (inherits(q, "error")) { info[[ct]] <- list(error = conditionMessage(q)); next }
    d$qvalue <- q$qvalues
    info[[ct]] <- list(n_tested = nrow(d), pi0 = q$pi0)
    out[[ct]] <- d[d$qvalue < 0.05 & abs(d$log2FoldChange) > 1, ]
  }
  list(sel = do.call(rbind, out), info = info)
}
sels <- lapply(routes, select_route)
sels_gt <- lapply(routes, select_route, op = ">")
op_check <- sapply(names(routes), function(rn) c(
  n_ge = nrow(sels[[rn]]$sel), n_gt = nrow(sels_gt[[rn]]$sel),
  n_baseMean_exactly_1 = sum(routes[[rn]]$baseMean == 1, na.rm = TRUE)))

## ---- step 4a/b: recovery of the published sets
setm <- function(s, p) { i <- length(intersect(s, p)); u <- length(union(s, p))
  c(n_route = length(s), n_published = length(p), overlap = i, recall = i / length(p),
    precision = if (length(s)) i / length(s) else NA, jaccard = if (u) i / u else NA) }
recov <- list(); lfc <- list()
for (rn in names(routes)) {
  s <- sels[[rn]]$sel
  for (ct in types) recov[[length(recov) + 1]] <- data.frame(route = rn, cell_type = ct,
    t(setm(s$ensembl[s$cell_type == ct], pub$ensembl[pub$cell_type == ct])))
  recov[[length(recov) + 1]] <- data.frame(route = rn, cell_type = "UNION",
    t(setm(unique(s$ensembl), unique(pub$ensembl))))
  r <- routes[[rn]]; m <- match(key(pub), key(r))
  for (ct in c(types, "ALL")) {
    w <- if (ct == "ALL") rep(TRUE, nrow(pub)) else pub$cell_type == ct
    x <- r$log2FoldChange[m][w]; y <- pub$log2FoldChange[w]; ok <- is.finite(x)
    lfc[[length(lfc) + 1]] <- data.frame(route = rn, cell_type = ct, n_pub = sum(w), n_finite = sum(ok),
      pearson = cor(x[ok], y[ok]), spearman = cor(x[ok], y[ok], method = "spearman"),
      sign_agree_of_finite = mean(sign(x[ok]) == sign(y[ok])), sign_agree_of_all = sum(sign(x[ok]) == sign(y[ok])) / sum(w))
  }
}
recov <- do.call(rbind, recov); lfc <- do.call(rbind, lfc)
write.table(recov, file.path(rd, osd, "recovery_vs_published.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
write.table(lfc, file.path(rd, osd, "log2fc_vs_published.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)

## ---- step 4c: ScTidy vs R like-for-like
pairs <- list(c("S_stim", "L_stim"), c("S_indstim", "L_indstim"), c("SE_stim", "E_stim"), c("SE_indstim", "E_indstim"))
lfl <- list()
for (pp in pairs) {
  a <- routes[[pp[1]]]; b <- routes[[pp[2]]]; sa <- sels[[pp[1]]]$sel; sb <- sels[[pp[2]]]$sel
  for (ct in c(types, "ALL")) {
    wa <- if (ct == "ALL") rep(TRUE, nrow(a)) else a$cell_type == ct
    ka <- key(a)[wa]; m <- match(ka, key(b))
    x <- a$log2FoldChange[wa]; y <- b$log2FoldChange[m]; ok <- is.finite(x) & is.finite(y)
    pa <- a$pvalue[wa]; pb <- b$pvalue[m]; okp <- is.finite(pa) & is.finite(pb) & pa > 0 & pb > 0
    A <- if (ct == "ALL") key(sa) else key(sa)[sa$cell_type == ct]
    B <- if (ct == "ALL") key(sb) else key(sb)[sb$cell_type == ct]
    tested_a <- sum(is.finite(a$pvalue[wa])); tested_b <- sum(is.finite(b$pvalue[if (ct == "ALL") TRUE else b$cell_type == ct]))
    lfl[[length(lfl) + 1]] <- data.frame(sctidy = pp[1], r = pp[2], cell_type = ct,
      n_de_sctidy = length(A), n_de_r = length(B), de_overlap = length(intersect(A, B)),
      de_jaccard = length(intersect(A, B)) / max(1, length(union(A, B))),
      n_tested_sctidy = tested_a, n_tested_r = tested_b, n_lfc_both = sum(ok),
      lfc_pearson = cor(x[ok], y[ok]), max_abs_dlfc = max(abs(x[ok] - y[ok])),
      max_abs_dlog10p = max(abs(log10(pa[okp]) - log10(pb[okp]))),
      median_abs_dlog10p = median(abs(log10(pa[okp]) - log10(pb[okp]))))
  }
}
lfl <- do.call(rbind, lfl)
write.table(lfl, file.path(rd, osd, "sctidy_vs_r_like_for_like.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)

## ---- criteria (pre-registered; design = the one of the best forensic config)
dn <- sub("^F_([a-z]+)_bp.$", "\\1", best)
cc <- lfl[lfl$sctidy == paste0("S_", dn) & lfl$cell_type %in% types, ]
cca <- lfl[lfl$sctidy == paste0("S_", dn) & lfl$cell_type == "ALL", ]
c1 <- list(design = dn, min_jaccard = min(cc$de_jaccard), min_lfc_pearson_per_type = min(cc$lfc_pearson),
           pooled_lfc_pearson = cca$lfc_pearson,
           pass = all(cc$de_jaccard >= 0.95) && all(cc$lfc_pearson >= 0.999) && cca$lfc_pearson >= 0.999)
rr <- recov$recall[recov$route == best & recov$cell_type == "UNION"]
sr <- recov$recall[recov$route == paste0("S_", dn) & recov$cell_type == "UNION"]
c2 <- list(r_route = best, r_union_recall = rr, sctidy_route = paste0("S_", dn), sctidy_union_recall = sr,
           diff_pp = 100 * (sr - rr), pass = abs(100 * (sr - rr)) <= 2)
for (rn in names(sels)) {
  s <- sels[[rn]]$sel
  write.table(s, gzfile(file.path(rd, osd, sprintf("selected_%s.tsv.gz", rn))), sep = "\t", quote = FALSE, row.names = FALSE)
}
res <- list(best_config = best, C1 = c1, C2 = c2, selection_op_check = op_check,
            qvalue_info = lapply(sels, `[[`, "info"),
            published = list(rows = as.list(table(pub$sheet)), union = length(unique(pub$ensembl)),
                             min_baseMean = min(pub$baseMean), min_abs_lfc = min(abs(pub$log2FoldChange)),
                             max_padj = max(pub$padj, na.rm = TRUE), n_padj_na = sum(is.na(pub$padj))),
            versions = list(qvalue = as.character(packageVersion("qvalue")), DESeq2 = as.character(packageVersion("DESeq2")),
                            edgeR = as.character(packageVersion("edgeR")), R = R.version.string))
writeLines(toJSON(res, auto_unbox = TRUE, digits = NA, pretty = TRUE), file.path(rd, osd, "metrics_core.json"))
options(width = 200)
cat("== agreement (ALL) ==\n"); print(agree[agree$cell_type == "ALL", ], digits = 4)
cat("== recovery UNION ==\n"); print(recov[recov$cell_type == "UNION", ], digits = 4)
cat("== op check ==\n"); print(op_check)
cat("== C1 ==\n"); str(c1); cat("== C2 ==\n"); str(c2)
