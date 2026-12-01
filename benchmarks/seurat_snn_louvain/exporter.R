#!/usr/bin/env Rscript --vanilla
# Seurat FindNeighbors (SNN) + FindClusters (ModularityOptimizer) oracle (reference Rscript
# SCTIDY_RSCRIPT: R 4.6.2, Seurat 6.0.1; versions recorded in versions.json).
# Output (arg 1, default "fixture"):
#   <ds>_embedding.f64  cells x dims, column-major float64 (synthetic, R RNG)
#   <ds>_nn.i32         cells x k exact (RANN) neighbour indices, 1-based, column-major
#   <ds>_snn.tsv        SNN triplets i j x (1-based, all stored entries)
#   <ds>_annoy_snn.tsv  SNN from the default annoy search (agreement report only)
#   <ds>_raw.tsv        RunModularityClusteringCpp output (0-based) per case
#   <ds>_clusters.tsv   FindClusters output (character labels) per case
#   singletons.tsv      GroupSingletons input/output on a crafted tie case
suppressPackageStartupMessages({ library(Matrix); library(Seurat); library(jsonlite) })
args <- commandArgs(TRUE); out <- if (length(args)) args[1] else "fixture"
dir.create(out, showWarnings = FALSE, recursive = TRUE)

make_data <- function(seed, n_per, n_dim, spread, n_noise) {
  set.seed(seed)
  centres <- matrix(rnorm(length(n_per) * n_dim, sd = 4), nrow = length(n_per))
  blocks <- lapply(seq_along(n_per), function(g)
    sweep(matrix(rnorm(n_per[g] * n_dim, sd = spread[g]), ncol = n_dim), 2, centres[g, ], "+"))
  noise <- matrix(runif(n_noise * n_dim, -8, 8), ncol = n_dim)
  m <- rbind(do.call(rbind, blocks), noise)
  rownames(m) <- sprintf("cell%04d", seq_len(nrow(m))); colnames(m) <- sprintf("PC_%d", seq_len(n_dim))
  m
}
datasets <- list(
  sep = make_data(11, c(220, 160, 120, 90, 60, 40), 15, c(1, 1.2, 0.8, 1.5, 1, 0.7), 10),
  hard = make_data(23, c(120, 100, 80), 10, c(2.5, 3, 2.8), 0))
cases <- expand.grid(algorithm = 1:3, resolution = c(0.3, 0.8, 1.5), seed = c(0L, 7L),
                     stringsAsFactors = FALSE)
cases <- rbind(cases, data.frame(algorithm = 1, resolution = 0.5, seed = 0L))
cases$modularity <- c(rep(1L, nrow(cases) - 1L), 2L)
cases$name <- sprintf("a%d_r%s_s%d_m%d", cases$algorithm, cases$resolution, cases$seed, cases$modularity)
write.table(cases, file.path(out, "cases.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)

write_snn <- function(g, path) {
  s <- summary(as(g, "dgCMatrix"))
  write.table(data.frame(i = s$i, j = s$j, x = sprintf("%.17g", s$x)), path,
              sep = "\t", quote = FALSE, row.names = FALSE)
}
for (ds in names(datasets)) {
  m <- datasets[[ds]]
  writeBin(as.vector(m), file.path(out, paste0(ds, "_embedding.f64")), size = 8, endian = "little")
  exact <- FindNeighbors(m, k.param = 20, nn.method = "rann", return.neighbor = TRUE, verbose = FALSE)
  writeBin(as.integer(as.vector(Indices(exact))), file.path(out, paste0(ds, "_nn.i32")), size = 4, endian = "little")
  g <- FindNeighbors(m, k.param = 20, nn.method = "rann", verbose = FALSE)$snn
  write_snn(g, file.path(out, paste0(ds, "_snn.tsv")))
  set.seed(1)
  ga <- FindNeighbors(m, k.param = 20, verbose = FALSE)$snn
  write_snn(ga, file.path(out, paste0(ds, "_annoy_snn.tsv")))
  raw <- list(); clus <- list()
  for (r in seq_len(nrow(cases))) {
    cs <- cases[r, ]
    raw[[cs$name]] <- Seurat:::RunModularityClusteringCpp(g, cs$modularity, cs$resolution, cs$algorithm,
                                                            10L, 10L, cs$seed, FALSE, "")
    fc <- FindClusters(g, modularity.fxn = cs$modularity, resolution = cs$resolution,
                       algorithm = cs$algorithm, n.start = 10, n.iter = 10,
                       random.seed = cs$seed, verbose = FALSE)
    clus[[cs$name]] <- as.character(fc[[1]])
  }
  write.table(as.data.frame(raw), file.path(out, paste0(ds, "_raw.tsv")), sep = "\t", quote = FALSE, row.names = FALSE)
  write.table(as.data.frame(clus), file.path(out, paste0(ds, "_clusters.tsv")), sep = "\t", quote = FALSE, row.names = FALSE)
}

# GroupSingletons: real SNN, one cell isolated (zero row/col -> all-cluster tie, sampled
# after set.seed(1)) plus one connected cell turned into its own singleton cluster.
g <- as(FindNeighbors(datasets$sep, k.param = 20, nn.method = "rann", verbose = FALSE)$snn, "dgCMatrix")
ids <- Seurat:::RunModularityClusteringCpp(g, 1L, 0.8, 1L, 10L, 10L, 0L, FALSE, "")
names(ids) <- rownames(g)
iso <- 5L; g[iso, ] <- 0; g[, iso] <- 0; g <- drop0(g)
ids_in <- ids; ids_in[iso] <- 100L; ids_in[300] <- 101L
ids_out <- Seurat:::GroupSingletons(ids_in, g, group.singletons = TRUE, verbose = FALSE)
write_snn(g, file.path(out, "singletons_snn.tsv"))
write.table(data.frame(ids_in = ids_in, ids_out = ids_out), file.path(out, "singletons.tsv"),
            sep = "\t", quote = FALSE, row.names = FALSE)
writeLines(toJSON(list(R = R.version.string, Seurat = as.character(packageVersion("Seurat")),
                       RANN = as.character(packageVersion("RANN")), RNGkind = RNGkind()),
                  auto_unbox = TRUE), file.path(out, "versions.json"))
