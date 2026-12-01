# Refit Gaussian s(x, bs = "cs") REML references with the installed mgcv.
#
# Usage: Rscript --vanilla gam_cs_refit.R <workdir>
#
# Input (written by export_gam_references.py):
#   manifest.csv  one row per case: id, k, n, ngrid, epsilon, penalty
#                 epsilon = NA  -> gam() with its default control
#                 epsilon = e   -> control = gam.control(epsilon = e)
#                 penalty = 1   -> also export the unscaled, unconstrained
#                                  smoothCon() cs penalty matrix
#   x.bin, y.bin, grid.bin  little-endian float64, cases concatenated in
#                 manifest order (binary so that the inputs reach R bit for bit)
#
# Output (all numbers come from this R process):
#   echo-x.bin, echo-y.bin, echo-grid.bin  the inputs exactly as R read them
#   fit.bin, se.bin                        predict(..., se.fit = TRUE) on grid
#   scalars.bin  per case: edf, scale, sp, raw_lambda, negative_reml, mp
#   penalty.bin  k*k column-major penalty for cases with penalty = 1
#   status.csv   id, converged, outer_conv
#   reference.csv  same format as the archived run-*/reference.R oracles
#   versions.txt   R.version.string, mgcv version, BLAS, LAPACK

args <- commandArgs(TRUE)
work <- args[[1]]
suppressPackageStartupMessages(library(mgcv))

read_f64 <- function(name, n) {
  con <- file(file.path(work, name), "rb")
  on.exit(close(con))
  v <- readBin(con, "double", n = n, size = 8, endian = "little")
  stopifnot(length(v) == n, length(readBin(con, "raw", n = 1)) == 0)
  v
}
write_f64 <- function(v, name) {
  con <- file(file.path(work, name), "wb")
  on.exit(close(con))
  writeBin(as.double(v), con, size = 8, endian = "little")
}
write_exact <- function(x, path) {
  for (name in names(x)) if (is.numeric(x[[name]])) x[[name]] <- sprintf("%.17g", x[[name]])
  write.table(x, path, sep = ",", row.names = FALSE, col.names = TRUE, quote = FALSE)
}

man <- read.csv(file.path(work, "manifest.csv"), stringsAsFactors = FALSE)
xs <- read_f64("x.bin", sum(man$n))
ys <- read_f64("y.bin", sum(man$n))
gs <- read_f64("grid.bin", sum(man$ngrid))

fit_all <- se_all <- scalars <- penalties <- numeric(0)
status <- vector("list", nrow(man))
table_rows <- vector("list", nrow(man))
oi <- 0
og <- 0
for (i in seq_len(nrow(man))) {
  row <- man[i, ]
  k <- as.integer(row$k)
  d <- data.frame(x = xs[oi + seq_len(row$n)], y = ys[oi + seq_len(row$n)])
  g <- data.frame(x = gs[og + seq_len(row$ngrid)])
  oi <- oi + row$n
  og <- og + row$ngrid
  b <- if (is.na(row$epsilon)) {
    gam(y ~ s(x, bs = "cs", k = k), data = d, method = "REML")
  } else {
    gam(y ~ s(x, bs = "cs", k = k), data = d, method = "REML",
        control = gam.control(epsilon = row$epsilon))
  }
  p <- predict(b, newdata = g, se.fit = TRUE)
  # Fixed-effect (null space) dimension, as in the archived oracles.
  G <- gam(y ~ s(x, bs = "cs", k = k), data = d, fit = FALSE)
  space <- mgcv:::totalPenaltySpace(G$S, G$H, G$off, ncol(G$X))
  sp <- as.numeric(b$sp)
  stopifnot(length(sp) == 1)
  vals <- c(sum(b$edf), b$sig2, sp, sp / b$smooth[[1]]$S.scale[[1]],
            as.numeric(b$gcv.ubre), ncol(space$Z))
  fit_all <- c(fit_all, as.numeric(p$fit))
  se_all <- c(se_all, as.numeric(p$se.fit))
  scalars <- c(scalars, vals)
  if (row$penalty == 1) {
    sm <- smoothCon(s(x, bs = "cs", k = k), d, absorb.cons = FALSE, scale.penalty = FALSE)[[1]]
    penalties <- c(penalties, as.numeric(sm$S[[1]]))
  }
  conv <- b$outer.info$conv
  status[[i]] <- data.frame(id = row$id, converged = b$converged,
                            outer_conv = if (is.null(conv)) NA_character_ else conv)
  table_rows[[i]] <- data.frame(id = row$id, fit = as.numeric(p$fit), se = as.numeric(p$se.fit),
    edf = vals[1], scale = vals[2], sp = sp, negative_reml = vals[5],
    mp = vals[6], converged = b$converged)
}
write_f64(xs, "echo-x.bin")
write_f64(ys, "echo-y.bin")
write_f64(gs, "echo-grid.bin")
write_f64(fit_all, "fit.bin")
write_f64(se_all, "se.bin")
write_f64(scalars, "scalars.bin")
write_f64(penalties, "penalty.bin")
write.csv(do.call(rbind, status), file.path(work, "status.csv"), row.names = FALSE)
write_exact(do.call(rbind, table_rows), file.path(work, "reference.csv"))
writeLines(c(R.version.string, paste("mgcv", packageVersion("mgcv")),
             sessionInfo()$BLAS, sessionInfo()$LAPACK),
           file.path(work, "versions.txt"))
