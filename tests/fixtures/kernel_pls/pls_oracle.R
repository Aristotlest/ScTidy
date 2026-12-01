# Black-box oracle driver for tests/test_kernel_pls_r_oracle.py (calls only public pls functions).
# Usage: Rscript --vanilla pls_oracle.R <bridge_dir>
suppressPackageStartupMessages(library(pls))
d <- commandArgs(TRUE)[1]
man <- read.table(file.path(d, "manifest.tsv"), header = TRUE, stringsAsFactors = FALSE)
rd <- function(f, n) readBin(f, "double", n = n, endian = "little")
wr <- function(x, f) writeBin(as.double(x), f, endian = "little")
keys <- c("scores", "loadings", "loading.weights", "projection", "Yloadings",
          "Yscores", "Xmeans", "Ymeans", "fitted.values", "residuals", "Xvar",
          "Xtotvar", "coefficients")
for (i in seq_len(nrow(man))) {
  id <- man$id[i]; n <- man$n[i]; p <- man$p[i]; q <- man$q[i]; A <- man$ncomp[i]
  X <- matrix(rd(file.path(d, paste0("X_", id, ".bin")), n * p), n, p)
  Y <- matrix(rd(file.path(d, paste0("Y_", id, ".bin")), n * q), n, q)
  f <- kernelpls.fit(X, Y, A, center = TRUE)
  pre <- file.path(d, paste0("R_", id, "_"))
  for (k in keys) wr(f[[k]], paste0(pre, k, ".bin"))
  dat <- data.frame(row.names = seq_len(n)); dat$Y <- Y; dat$X <- X
  m <- plsr(Y ~ X, ncomp = A, data = dat, method = "kernelpls", center = TRUE)
  wr(max(abs(unclass(m$fitted.values) - unclass(f$fitted.values))), paste0(pre, "plsr_vs_fit.bin"))
  wr(R2(m, estimate = "train", intercept = TRUE)$val[1, , ], paste0(pre, "R2.bin"))
  wr(RMSEP(m, estimate = "train", intercept = TRUE)$val[1, , ], paste0(pre, "RMSEP.bin"))
}
cat("done", nrow(man), "\n")
