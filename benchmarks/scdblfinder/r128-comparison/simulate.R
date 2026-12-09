#!/usr/bin/env Rscript --vanilla
# Synthetic scenarios for the scDblFinder 1.28.0 vs scTidy full-pipeline
# comparison. Singlets are negative-binomial draws from per-type profiles;
# planted doublets are heterotypic: one draw from the summed means of two
# different types with summed library sizes. Each cell gets the true type as
# its cluster label; a doublet is labelled with its first parent's type (what
# a clustering usually does with a heterotypic doublet).
# Output dir = arg 1: <scenario>/counts.mtx (genes x cells), genes.txt,
# cells.csv (cell, truth, cluster), scenario.json.
suppressPackageStartupMessages({library(Matrix); library(jsonlite)})
out <- commandArgs(TRUE)[1]
scenarios <- list(
  S1 = list(n = 2000L, types = 5L, rate = 0.08, genes = 2000L, seed = 101L),
  S2 = list(n = 1500L, types = 3L, rate = 0.05, genes = 1500L, seed = 202L),
  S3 = list(n = 3000L, types = 8L, rate = 0.10, genes = 2000L, seed = 303L))
for (nm in names(scenarios)) {
  s <- scenarios[[nm]]; set.seed(s$seed)
  base <- rgamma(s$genes, shape = 0.3, rate = 0.3)
  prof <- sapply(seq_len(s$types), function(k) {
    m <- base; up <- sample(s$genes, round(0.05 * s$genes))
    m[up] <- m[up] * runif(length(up), 3, 12); m / sum(m)
  })
  nd <- round(s$rate * s$n); ns <- s$n - nd
  type_s <- sample(seq_len(s$types), ns, TRUE)
  lib_s <- rlnorm(ns, log(2500), 0.45)
  mu_s <- prof[, type_s] %*% Diagonal(x = lib_s)
  ta <- sample(seq_len(s$types), nd, TRUE)
  tb <- vapply(ta, function(a) sample(setdiff(seq_len(s$types), a), 1L), 1L)
  mu_d <- prof[, ta] %*% Diagonal(x = rlnorm(nd, log(2500), 0.45)) +
          prof[, tb] %*% Diagonal(x = rlnorm(nd, log(2500), 0.45))
  mu <- as.matrix(cbind(mu_s, mu_d))
  counts <- matrix(rnbinom(length(mu), mu = mu, size = 5), nrow(mu))
  perm <- sample(ncol(counts))  # doublets interleaved with singlets
  counts <- Matrix(counts[, perm], sparse = TRUE)
  truth <- c(rep("singlet", ns), rep("doublet", nd))[perm]
  cluster <- paste0("T", c(type_s, ta))[perm]
  cells <- sprintf("%s_c%04d", nm, seq_len(ncol(counts)))
  genes <- sprintf("g%04d", seq_len(nrow(counts)))
  d <- file.path(out, nm); dir.create(d, recursive = TRUE, showWarnings = FALSE)
  writeMM(counts, file.path(d, "counts.mtx"))
  writeLines(genes, file.path(d, "genes.txt"))
  write.csv(data.frame(cell = cells, truth = truth, cluster = cluster), file.path(d, "cells.csv"), row.names = FALSE)
  write_json(c(s, list(name = nm, n_doublets = nd, zero_library_cells = sum(colSums(counts) == 0))),
             file.path(d, "scenario.json"), auto_unbox = TRUE)
  cat(nm, ": ", ncol(counts), " cells, ", nd, " doublets, median library ", median(colSums(counts)), "\n", sep = "")
}
