# Oracle for sctidy/integration/_harmony_r.py: harmony 2.1.0 RunHarmony on a synthetic embedding.
# Run: <r46 env>/bin/Rscript --vanilla benchmarks/harmony_r/exporter.R <outdir>
suppressPackageStartupMessages(library(harmony))
args <- commandArgs(trailingOnly = TRUE)
out <- if (length(args)) args[[1]] else "tests/fixtures/harmony_r/fixture"
dir.create(out, recursive = TRUE, showWarnings = FALSE)
wbin <- function(x, f) writeBin(as.double(x), file.path(out, f), endian = "little")

# Synthetic embedding: 6 cell types x 3 batches with unequal composition (batch c
# lacks types 5-6 so some clusters fall under batch.prop.cutoff), batch shifts.
set.seed(20261128)
n_type <- 6; d <- 20
centers <- matrix(rnorm(n_type * d, sd = 4), n_type, d)
comp <- rbind(a = c(80, 60, 50, 40, 30, 40), b = c(40, 70, 60, 50, 60, 20), c = c(90, 80, 70, 60, 0, 0))
batch_shift <- matrix(rnorm(3 * d, sd = 1.5), 3, d)
rows <- list(); lab <- character(); typ <- integer()
for (b in seq_len(3)) for (t in seq_len(n_type)) {
  m <- comp[b, t]; if (m == 0) next
  rows[[length(rows) + 1]] <- sweep(matrix(rnorm(m * d), m, d), 2, centers[t, ] + batch_shift[b, ], "+")
  lab <- c(lab, rep(rownames(comp)[b], m)); typ <- c(typ, rep(t, m))
}
Z <- do.call(rbind, rows)
perm <- sample(nrow(Z)); Z <- Z[perm, ]; lab <- lab[perm]; typ <- typ[perm]
donor <- ifelse(seq_len(nrow(Z)) %% 2 == 0, "d2", "d1")
wbin(t(Z), "Z.f64")   # dims x cells, column-major -> cells rows when read as (N, d) C-order
writeLines(lab, file.path(out, "batch.txt")); writeLines(donor, file.path(out, "donor.txt"))
writeLines(as.character(typ), file.path(out, "type.txt"))

# k-means initialisation alone (float input after column L2 normalisation).
Zn <- t(Z); Zn <- sweep(Zn, 2, sqrt(colSums(Zn^2)), "/")
set.seed(7); Y <- harmony:::kmeans_centers(Zn, 25L, FALSE)
wbin(Y, "kmeans_centers_seed7_K25.f64")

configs <- list(
  seurat = list(seed = 42, vars = "batch", theta = NULL, lambda = 1,
                opts = harmony_options(max.iter.cluster = 20, epsilon.cluster = 1e-5, epsilon.harmony = 0.01)),
  defaults = list(seed = 1, vars = "batch", theta = NULL, lambda = NULL, opts = harmony_options()),
  twocov = list(seed = 3, vars = c("batch", "donor"), theta = c(2, 1), lambda = c(1, 0.5),
                opts = harmony_options(max.iter.cluster = 20, epsilon.cluster = 1e-5))
)
meta <- data.frame(batch = lab, donor = donor)
summary <- list()
for (nm in names(configs)) {
  cf <- configs[[nm]]
  set.seed(cf$seed)
  obj <- RunHarmony(Z, meta, cf$vars, theta = cf$theta, lambda = cf$lambda, verbose = FALSE,
                    return_object = TRUE, .options = cf$opts)
  emb <- t(obj$getZcorr())
  wbin(t(emb), paste0("harmony_", nm, ".f64"))
  summary[[nm]] <- list(seed = cf$seed, vars = cf$vars, kmeans_rounds = as.integer(obj$kmeans_rounds),
                        objective_harmony = sprintf("%.9g", obj$objective_harmony), K = obj$K)
}
prov <- list(R = R.version.string, harmony = as.character(packageVersion("harmony")),
             RcppArmadillo = as.character(packageVersion("RcppArmadillo")),
             BLAS = sessionInfo()$BLAS, collate = Sys.getlocale("LC_COLLATE"),
             n_cells = nrow(Z), dims = d, configs = summary)
jsonlite::write_json(prov, file.path(out, "provenance.json"), auto_unbox = TRUE, pretty = TRUE)
cat("done\n")
