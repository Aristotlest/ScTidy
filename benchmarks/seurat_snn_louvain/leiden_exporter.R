#!/usr/bin/env Rscript --vanilla
# Seurat FindClusters(algorithm = 4, Leiden) oracle on the SNN graphs written by exporter.R
# (reference Rscript SCTIDY_RSCRIPT: R 4.6.2, Seurat 6.0.1; versions in leiden_versions.json).
# Usage: leiden_exporter.R <fixture dir with <ds>_snn.tsv> <output dir> (normally the same dir).
# Output:
#   leiden_cases.tsv                 resolution x seed grid
#   <ds>_leiden_clusters.tsv         FindClusters labels, default leiden_method = "leidenbase"
#   <ds>_leiden_igraph_clusters.tsv  FindClusters labels, leiden_method = "igraph" (reference only)
suppressPackageStartupMessages({ library(Matrix); library(Seurat); library(jsonlite) })
args <- commandArgs(TRUE); fix <- args[1]; out <- if (length(args) > 1) args[2] else fix
dir.create(out, showWarnings = FALSE, recursive = TRUE)
cases <- expand.grid(resolution = c(0.3, 0.8, 1.5), seed = c(0L, 7L), stringsAsFactors = FALSE)
cases$name <- sprintf("leiden_r%s_s%d", cases$resolution, cases$seed)
write.table(cases, file.path(out, "leiden_cases.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
for (ds in c("sep", "hard")) {
  t <- read.delim(file.path(fix, paste0(ds, "_snn.tsv")), colClasses = c("integer", "integer", "character"))
  n <- max(t$i, t$j)
  g <- sparseMatrix(i = t$i, j = t$j, x = as.numeric(t$x), dims = c(n, n))
  dimnames(g) <- list(sprintf("cell%04d", seq_len(n)), sprintf("cell%04d", seq_len(n)))
  g <- as.Graph(g)
  clus <- list(); igr <- list()
  for (r in seq_len(nrow(cases))) {
    cs <- cases[r, ]
    fc <- suppressWarnings(FindClusters(g, algorithm = 4, resolution = cs$resolution,
                                        random.seed = cs$seed, n.iter = 10, verbose = FALSE))
    clus[[cs$name]] <- as.character(fc[[1]])
    set.seed(1)
    fi <- suppressWarnings(FindClusters(g, algorithm = 4, leiden_method = "igraph",
                                        resolution = cs$resolution, random.seed = cs$seed,
                                        n.iter = 10, verbose = FALSE))
    igr[[cs$name]] <- as.character(fi[[1]])
  }
  write.table(as.data.frame(clus), file.path(out, paste0(ds, "_leiden_clusters.tsv")), sep = "\t", quote = FALSE, row.names = FALSE)
  write.table(as.data.frame(igr), file.path(out, paste0(ds, "_leiden_igraph_clusters.tsv")), sep = "\t", quote = FALSE, row.names = FALSE)
}
writeLines(toJSON(list(R = R.version.string, Seurat = as.character(packageVersion("Seurat")),
                       leidenbase = as.character(packageVersion("leidenbase")),
                       igraph = as.character(packageVersion("igraph"))),
                  auto_unbox = TRUE), file.path(out, "leiden_versions.json"))
