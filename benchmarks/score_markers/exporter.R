# Oracle for sc_markers.score_markers: scran::scoreMarkers defaults.
# Run with the reference Rscript (SCTIDY_RSCRIPT; R 4.6.2, scran 1.42.0):
#   Rscript --vanilla exporter.R <fixture_dir>
# Versions are recorded in versions.json.
args <- commandArgs(TRUE); out <- args[1]
dir.create(out, showWarnings = FALSE, recursive = TRUE)
suppressPackageStartupMessages({library(scran); library(Matrix); library(jsonlite)})
fmt <- function(x) ifelse(is.na(x), "NA", sprintf("%.17g", x))
make <- function(seed, sizes, levels, ngenes) {
  set.seed(seed)
  n <- sum(sizes)
  groups <- factor(rep(names(sizes), sizes), levels = levels)
  perm <- sample(n); groups <- groups[perm]
  mu <- matrix(rexp(ngenes * length(sizes), 1), ngenes, dimnames = list(NULL, names(sizes)))
  x <- matrix(0, ngenes, n)
  for (j in seq_len(n)) {
    counts <- rpois(ngenes, mu[, as.character(groups[j])] * runif(1, 0.5, 2))
    x[, j] <- log1p(counts / sum(pmax(counts, 1)) * 1e4)
  }
  x[1, ] <- 0                                       # all zero
  x[2, ] <- ifelse(groups == levels[1], 2, 0)       # zero within-group variance
  x[3, ] <- round(x[3, ], 0)                        # heavy ties
  x[4, ] <- 1.5                                     # constant
  rownames(x) <- sprintf("G%03d", seq_len(ngenes)); colnames(x) <- sprintf("c%03d", seq_len(n))
  list(x = x, groups = groups)
}
cases <- list(
  main = make(11, c(b = 30, a = 25, d = 12, c = 6), c("b", "a", "d", "c"), 120),
  tiny = make(12, c(p = 8, q = 5, r = 2), c("r", "p", "q"), 40))
for (nm in names(cases)) {
  cs <- cases[[nm]]
  write.table(data.frame(gene = rownames(cs$x), apply(cs$x, 2, fmt), check.names = FALSE),
              file.path(out, paste0(nm, "_x.tsv")), sep = "\t", quote = FALSE, row.names = FALSE)
  write.table(data.frame(cell = colnames(cs$x), group = as.character(cs$groups)),
              file.path(out, paste0(nm, "_groups.tsv")), sep = "\t", quote = FALSE, row.names = FALSE)
  writeLines(levels(cs$groups), file.path(out, paste0(nm, "_levels.txt")))
  mats <- list(dense = cs$x, sparse = as(cs$x, "dgCMatrix"))
  res <- scoreMarkers(mats$sparse, groups = cs$groups)
  dres <- scoreMarkers(mats$dense, groups = cs$groups)
  writeLines(names(res), file.path(out, paste0(nm, "_names.txt")))
  for (g in names(res)) {
    df <- as.data.frame(res[[g]])
    dd <- as.data.frame(dres[[g]])
    stopifnot(isTRUE(all.equal(df, dd)))
    write.table(data.frame(gene = rownames(df), lapply(df, fmt), check.names = FALSE),
                file.path(out, paste0(nm, "_", g, ".tsv")), sep = "\t", quote = FALSE, row.names = FALSE)
  }
}
writeLines(toJSON(list(scran = as.character(packageVersion("scran")),
  scuttle = as.character(packageVersion("scuttle")), R = R.version.string), auto_unbox = TRUE),
  file.path(out, "versions.json"))
