#!/usr/bin/env Rscript --vanilla
# =====================================================================
# Minimal R oracle exporter for scDblFinder 1.28.0 CLUSTER-mode sampling
# provenance.  READ-ONLY instrumentation: uses base::trace() to hook the
# installed package functions in memory.  It does NOT edit any package
# .R file and does NOT re-sample.  It captures the *actual* native
# sample() returns by reading local frame variables at a safe statement
# index, so the recorded members are exactly those that fed meta$mu.
#
# Captured provenance:
#   * ordinary cell-pair parent indices  (getCellPairs return)
#   * metacell ACTUAL sampled memberships (local `meta` inside .getMetaCells)
#   * triplet metacell memberships + expand.grid ancestry indices
#   * artificial counts per kind (ordinary / metacell / triplet)
# Output: JSON + CSV under the output dir given as arg 1.
# =====================================================================
suppressPackageStartupMessages({
  library(Matrix); library(scDblFinder); library(SingleCellExperiment); library(BiocParallel)
})
args <- commandArgs(TRUE)
outdir <- if (length(args) >= 1) args[1] else "."
dir.create(outdir, showWarnings = FALSE, recursive = TRUE)
stopifnot(as.character(packageVersion("scDblFinder")) == "1.28.0")
ns <- asNamespace("scDblFinder")
main <- function() {
on.exit({
  for (fn in c(".getMetaCells", "getCellPairs", "getArtificialDoublets"))
    untrace(fn, where = ns)
  rm(list = ".CAP", envir = .GlobalEnv)
}, add = TRUE)

# ---- capture sink (plain environment in .GlobalEnv so tracers can see it) ----
CAP <- new.env(parent = emptyenv())
CAP$meta_calls   <- list()   # one entry per .getMetaCells invocation
CAP$cellpair_calls <- list() # one entry per getCellPairs invocation
assign(".CAP", CAP, envir = .GlobalEnv)

js <- function(v, p) jsonlite::write_json(v, p, auto_unbox = TRUE, pretty = TRUE, digits = 17, null = "null", na = "null")

# ---------------------------------------------------------------------
# HOOK 1 (strategy a): .getMetaCells
#   trace at statement position 5 -> `meta` (built at pos 4 by lapply) is in
#   scope and holds the REAL sampled integer indices into the LOCAL x.
#   We also record colnames(x) so local idx -> cell id mapping is exact.
# ---------------------------------------------------------------------
trace(".getMetaCells", where = ns, print = FALSE, at = 5, tracer = quote({
  cap <- get(".CAP", envir = .GlobalEnv)
  local_ids <- colnames(x)
  # `meta` = list over clusters -> list over metacells -> integer vector (sampled cols of x)
  rec <- list()
  cl_names <- names(cli)
  for (ci in seq_along(meta)) {
    cl <- cl_names[ci]
    for (mi in seq_along(meta[[ci]])) {
      member_local <- as.integer(meta[[ci]][[mi]])
      rec[[length(rec) + 1L]] <- list(
        cluster       = cl,
        metacell_rank = mi,
        member_local_idx = member_local,                        # 1-based idx into local x
        member_ids    = if (is.null(local_ids)) NA else local_ids[member_local]
      )
    }
  }
  cap$meta_calls[[length(cap$meta_calls) + 1L]] <- list(
    n.meta.cells   = n.meta.cells,
    meta.cell.size = meta.cell.size,
    n_local_cells  = ncol(x),
    local_ids      = if (is.null(local_ids)) NA else local_ids,
    local_clusters = as.character(clusters),
    members        = rec
  )
}), exit = quote({
  cap <- get(".CAP", envir = .GlobalEnv)
  pos <- length(cap$meta_calls)
  rec <- cap$meta_calls[[pos]]
  recomputed <- vapply(rec$members, function(m)
    Matrix::rowMeans(x[, m$member_local_idx, drop = FALSE]), double(nrow(x)))
  native <- as.matrix(returnValue()$mu)
  delta <- max(abs(recomputed - native))
  stopifnot(delta == 0)
  rec$mu <- unname(native)
  rec$max_abs_diff <- delta
  cap$meta_calls[[pos]] <- rec
  cat(sprintf("mu self-check call %d: max_abs_diff=%g\n", pos, delta))
}))

# ---------------------------------------------------------------------
# HOOK 2: getCellPairs  (ordinary + metacell pair indices)
#   exit tracer reads returnValue(): data.frame cell1/cell2/orig.clusters.
#   These are indices into the `clusters` vector passed to getCellPairs.
# ---------------------------------------------------------------------
trace("getCellPairs", where = ns, print = FALSE, exit = quote({
  cap <- get(".CAP", envir = .GlobalEnv)
  rv <- returnValue()
  cap$cellpair_calls[[length(cap$cellpair_calls) + 1L]] <- list(
    clusters = as.character(clusters),
    requested = n,
    n_pairs = nrow(rv),
    cell1   = as.integer(rv$cell1),
    cell2   = as.integer(rv$cell2),
    orig    = as.character(rv$orig.clusters)
  )
}))

# ---------------------------------------------------------------------
# HOOK 3: getArtificialDoublets exit -> artificial counts per kind, trimmed ids
# ---------------------------------------------------------------------
trace("getArtificialDoublets", where = ns, print = FALSE,
  tracer = quote({
    cap <- get(".CAP", envir = .GlobalEnv)
    cap$gad_input_ids <- colnames(x)   # pre-trim input ids
  }),
  exit = quote({
    cap <- get(".CAP", envir = .GlobalEnv)
    rv <- returnValue()
    ids <- colnames(rv$counts)
    kind <- rep("ordinary", length(ids))
    kind[grepl("^artMetaDbl", ids)] <- "metacell"
    kind[grepl("^artTriplet", ids)] <- "triplet"
    kind[grepl("^rDbl",       ids)] <- "random"
    cap$gad <- list(
      n_artificial = length(ids),
      artificial_ids = ids,
      kind = kind,
      origins = as.character(rv$origins),
      counts_by_kind = as.list(table(kind))
    )
  }))

# =====================================================================
# Deterministic synthetic fixture: 3 clusters, well-separated, enough
# cells per cluster to enable metacells (>=3 clusters) AND triplets
# (each cluster >= n/10).  Small so run is fast & reproducible.
# =====================================================================
set.seed(1)
ngenes <- 40L
per_cl <- 40L
clusters <- rep(c("A","B","C"), each = per_cl)
ncells <- length(clusters)
# cluster-specific mean programs
base_mu <- matrix(rpois(ngenes * 3, lambda = 2), nrow = ngenes)
mk <- function(cl_mu, nc) matrix(rpois(ngenes * nc, lambda = pmax(cl_mu, 0.2)), nrow = ngenes)
X <- cbind(
  mk(base_mu[,1] + c(rep(8,10), rep(0, ngenes-10)), per_cl),
  mk(base_mu[,2] + c(rep(0,10), rep(8,10), rep(0, ngenes-20)), per_cl),
  mk(base_mu[,3] + c(rep(0,20), rep(8,10), rep(0, ngenes-30)), per_cl)
)
rownames(X) <- paste0("g", seq_len(ngenes))
colnames(X) <- paste0("cell", seq_len(ncells))
X <- as(X, "CsparseMatrix")
write.csv(as.matrix(X), file.path(outdir, "counts.csv"))
write.csv(data.frame(cell_id = colnames(X), cluster = clusters),
          file.path(outdir, "clusters.csv"), row.names = FALSE)
sce <- SingleCellExperiment(list(counts = X))

register(SerialParam())
SEED <- 42L
set.seed(SEED)
# returnType="counts" stops right after getArtificialDoublets -> no scoring,
# keeps run tiny and fully exercises the sampling path we care about.
res <- scDblFinder(sce, clusters = clusters, nfeatures = ngenes, dims = 5,
                   returnType = "counts", verbose = FALSE, BPPARAM = SerialParam())

# ---- untrace so we leave the in-memory package clean ----


# =====================================================================
# Emit provenance
# =====================================================================
cap <- get(".CAP", envir = .GlobalEnv)

# metacell call 1 = within-cluster metacells (n.meta.cells=2, size=30)
# metacell call 2 (if present) = triplet metacells (n.meta.cells=1, size=100)
meta_summary <- lapply(seq_along(cap$meta_calls), function(i) {
  mc <- cap$meta_calls[[i]]
  list(
    call_index = i,
    role = if (mc$n.meta.cells == 1 && mc$meta.cell.size == 100) "triplet_metacells"
           else if (mc$n.meta.cells == 2 && mc$meta.cell.size == 30) "ordinary_metacells"
           else "other",
    n.meta.cells = mc$n.meta.cells,
    meta.cell.size = mc$meta.cell.size,
    local_ids = mc$local_ids,
    local_clusters = mc$local_clusters,
    mu = mc$mu,
    max_abs_diff = mc$max_abs_diff,
    n_local_cells = mc$n_local_cells,
    n_metacells = length(mc$members),
    members = mc$members
  )
})

# triplet ancestry: for the triplet metacell call, reconstruct expand.grid
# i<j<k over the metacells and attach each metacell's real member ids.
triplet_block <- NULL
tri_idx <- which(vapply(meta_summary, function(m) m$role == "triplet_metacells", logical(1)))
if (length(tri_idx) == 1) {
  tm <- meta_summary[[tri_idx]]
  M <- tm$n_metacells
  if (M >= 3) {
    trip <- list()
    for (k in seq_len(M)) for (j in seq_len(k-1)) for (i in seq_len(j-1)) {
      trip[[length(trip)+1L]] <- list(
        metacell_triplet = c(i, j, k),
        ancestry_ids = list(
          tm$members[[i]]$member_ids,
          tm$members[[j]]$member_ids,
          tm$members[[k]]$member_ids
        )
      )
    }
    triplet_block <- list(n_metacells = M, n_triplets = length(trip), triplets = trip)
  }
}

out <- list(
  scDblFinder_version = as.character(packageVersion("scDblFinder")),
  R_version = R.version.string,
  seed = SEED,
  fixture = list(ngenes = ngenes, ncells = ncells,
                 cluster_sizes = as.list(table(clusters))),
  gad = cap$gad,
  n_getCellPairs_calls = length(cap$cellpair_calls),
  cellpair_calls = cap$cellpair_calls,
  n_getMetaCells_calls = length(cap$meta_calls),
  metacells = meta_summary,
  triplet_ancestry = triplet_block
)
js(out, file.path(outdir, "cluster_provenance.json"))

# flat CSV of metacell members for easy diffing
rows <- list()
for (m in meta_summary) for (mem in m$members) {
  rows[[length(rows)+1L]] <- data.frame(
    role = m$role, cluster = mem$cluster, metacell_rank = mem$metacell_rank,
    member_local_idx = paste(mem$member_local_idx, collapse = " "),
    member_ids = paste(mem$member_ids, collapse = " "),
    stringsAsFactors = FALSE)
}
if (length(rows)) write.csv(do.call(rbind, rows), file.path(outdir, "metacell_members.csv"), row.names = FALSE)

cat("OK exporter finished. Output in", outdir, "\n")
cat("n getMetaCells calls:", length(cap$meta_calls), "\n")
cat("n getCellPairs calls:", length(cap$cellpair_calls), "\n")
cat("n artificial:", cap$gad$n_artificial, "\n")
print(cap$gad$counts_by_kind)

}
main()
