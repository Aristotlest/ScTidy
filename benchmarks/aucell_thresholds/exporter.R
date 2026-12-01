# Oracle for sc_aucell_thresholds: AUCell::AUCell_exploreThresholds after set.seed().
# Run with the reference Rscript (SCTIDY_RSCRIPT; R 4.6.2, AUCell 1.36.0, mixtools 2.0.0.1):
#   Rscript --vanilla exporter.R <fixture_dir>
# Versions are recorded in components.json.
suppressPackageStartupMessages({library(AUCell); library(mixtools); library(jsonlite)})
out <- commandArgs(TRUE)[1]
dir.create(out, showWarnings = FALSE, recursive = TRUE)

sim <- function(n, seed) {
  set.seed(seed)
  clip <- function(v) pmin(pmax(v, 0), 1)
  m <- rbind(
    bimodal   = clip(c(rnorm(round(n * .7), .05, .015), rnorm(n - round(n * .7), .22, .03))),
    normal    = clip(rnorm(n, .12, .02)),
    zeroheavy = clip(ifelse(runif(n) < .85, 0, rnorm(n, .15, .04))),
    allzero   = rep(0, n),
    skewed    = clip(rgamma(n, 2, 40)),
    trimodal  = clip(c(rnorm(round(n * .5), .03, .01), rnorm(round(n * .3), .12, .015),
                       rnorm(n - round(n * .5) - round(n * .3), .3, .02))),
    lowvals   = clip(rbeta(n, 2, 60)),
    ties      = round(clip(c(rnorm(round(n * .6), .04, .01), rnorm(n - round(n * .6), .16, .02))), 3))
  colnames(m) <- sprintf("cell%04d", seq_len(n))
  m
}
cases <- list(large = list(n = 600, data_seed = 11, seed = 123),
              small = list(n = 60, data_seed = 5, seed = 42),
              mid = list(n = 150, data_seed = 8, seed = 7))
for (nm in names(cases)) {
  cs <- cases[[nm]]
  m <- sim(cs$n, cs$data_seed)
  full <- matrix(sprintf("%.17g", m), nrow(m), dimnames = dimnames(m))   # exact round trip
  write.table(data.frame(regulon = rownames(m), full, check.names = FALSE),
              file.path(out, paste0("auc_", nm, ".tsv")), sep = "\t", quote = FALSE,
              row.names = FALSE)
  set.seed(cs$seed)
  res <- suppressWarnings(AUCell_exploreThresholds(m, plotHist = FALSE, assignCells = FALSE))
  rows <- do.call(rbind, lapply(names(res), function(r) {
    th <- res[[r]]$aucThr$thresholds
    data.frame(regulon = r, method = rownames(th), threshold = sprintf("%.17g", th[, "threshold"]),
               n_cells = th[, "nCells"], stringsAsFactors = FALSE)
  }))
  write.table(rows, file.path(out, paste0("candidates_", nm, ".tsv")), sep = "\t", quote = FALSE,
              row.names = FALSE)
  sel <- data.frame(regulon = names(res),
                    method = vapply(res, function(x) names(x$aucThr$selected)[1] %||% "", ""),
                    selected = vapply(res, function(x) sprintf("%.17g", unname(x$aucThr$selected)[1]), ""),
                    comment = vapply(res, function(x) x$aucThr$comment, ""), stringsAsFactors = FALSE)
  write.table(sel, file.path(out, paste0("selected_", nm, ".tsv")), sep = "\t", quote = FALSE,
              row.names = FALSE)
  # RNG position after the call, to check stream consumption
  writeLines(sprintf("%.17g", runif(3)), file.path(out, paste0("after_", nm, ".txt")))
}
# component oracles
set.seed(99); writeLines(sprintf("%.17g", rexp(2000)), file.path(out, "rexp_seed99.txt"))
m <- sim(600, 11)
set.seed(3)
em <- lapply(c(2, 3), function(k) {
  capture.output(f <- mixtools::normalmixEM(sort(m["bimodal", ]), k = k, fast = FALSE, verb = FALSE))
  list(k = k, lambda = sprintf("%.17g", f$lambda), mu = sprintf("%.17g", f$mu),
       sigma = sprintf("%.17g", f$sigma), loglik = sprintf("%.17g", f$loglik),
       n_iter = length(f$all.loglik) - 1, restarts = f$restarts)
})
d <- density(m["bimodal", ], adjust = 2, cut = 0)
writeLines(sprintf("%.17g", d$y), file.path(out, "density_bimodal_y.txt"))
writeLines(sprintf("%.17g", d$x), file.path(out, "density_bimodal_x.txt"))
h <- hist(c(0, m["skewed", ] / max(m["skewed", ])), breaks = 100, plot = FALSE)
write_json(list(em = em, hist_counts = h$counts, hist_breaks = sprintf("%.17g", h$breaks),
                versions = list(R = R.version.string, AUCell = as.character(packageVersion("AUCell")),
                                mixtools = as.character(packageVersion("mixtools")))),
           file.path(out, "components.json"), auto_unbox = TRUE, pretty = TRUE)
