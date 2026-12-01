#!/usr/bin/env Rscript --vanilla
# createDoublets (scDblFinder 1.28.0) replay oracle, cluster mode with size
# adjustment (adjustSize = halfSize = resamp = 0.25, the getArtificialDoublets
# defaults). READ-ONLY: the installed function is called as is; the draws are
# recovered by replaying its RNG sequence (sample.int for the adjusted subset,
# then for the halved = resampled subset), and the pre-Poisson means come from
# a local copy of the function whose environment maps rpois/as.integer to the
# identity (the copy draws no Poisson numbers, so the sample.int sequence is the
# same). Output: create_doublets.json in the fixture dir given as arg 1.
suppressPackageStartupMessages({library(Matrix); library(scDblFinder); library(jsonlite)})
args <- commandArgs(TRUE); out <- args[1]
stopifnot(as.character(packageVersion("scDblFinder")) == "1.28.0")
set.seed(20261127)
ng <- 30L; per <- 8L
cl <- rep(c("A", "B", "C"), each = per)
mu <- sapply(seq_along(cl), function(i) rgamma(ng, 1, 1) * c(A = 1, B = 2.5, C = 0.6)[cl[i]] * 4)
x <- Matrix(matrix(rpois(length(mu), mu), ng), sparse = TRUE)
dimnames(x) <- list(sprintf("g%02d", seq_len(ng)), sprintf("c%02d", seq_along(cl)))
cand <- expand.grid(i = seq_along(cl), j = seq_along(cl))
cand <- cand[cl[cand$i] != cl[cand$j], ]
dbl.idx <- as.matrix(cand[sample(nrow(cand), 40L), ])
dimnames(dbl.idx) <- NULL
clusters <- factor(cl)
seed <- 7L; np <- nrow(dbl.idx)

set.seed(seed)
res <- createDoublets(x, dbl.idx, clusters = clusters, adjustSize = 0.25, halfSize = 0.25, resamp = 0.25)
set.seed(seed)
w_adj <- sample.int(np, size = round(0.25 * np))
w_half <- sample.int(np, size = ceiling(0.25 * np))

f <- createDoublets
environment(f) <- list2env(list(rpois = function(n, lambda) lambda, as.integer = function(x) x),
                           parent = environment(createDoublets))
set.seed(seed)
lam <- f(x, dbl.idx, clusters = clusters, adjustSize = 0.25, halfSize = 0.25, resamp = 0.25)

write_json(list(scDblFinder_version = as.character(packageVersion("scDblFinder")),
                R_version = R.version.string, counts = as.matrix(x), clusters = cl,
                pairs = dbl.idx, adjusted = w_adj, half = w_half,
                result = as.matrix(res), lambda = as.matrix(lam)),
           file.path(out, "create_doublets.json"), auto_unbox = TRUE, digits = I(17), matrix = "rowmajor")
cat("createDoublets oracle OK:", length(intersect(w_adj, w_half)), "pairs both adjusted and halved\n")
