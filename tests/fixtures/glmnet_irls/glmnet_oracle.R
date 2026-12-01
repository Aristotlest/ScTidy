# Black-box oracle driver for tests/test_glmnet_irls_r_oracle.py (calls only public glmnet functions).
# Usage: Rscript --vanilla glmnet_oracle.R <bridge_dir>
suppressPackageStartupMessages(library(glmnet))
d <- commandArgs(TRUE)[1]
man <- read.table(file.path(d, "manifest.tsv"), header = TRUE, stringsAsFactors = FALSE)
rd <- function(id, k, n) readBin(file.path(d, paste0(k, "_", id, ".bin")), "double", n = n, endian = "little")
wr <- function(x, id, k) writeBin(as.double(x), file.path(d, paste0("R_", id, "_", k, ".bin")), endian = "little")
for (i in seq_len(nrow(man))) {
  id <- man$id[i]; n <- man$n[i]; p <- man$p[i]
  X <- matrix(rd(id, "X", n * p), n, p); y <- rd(id, "y", n); w <- rd(id, "w", n)
  pf <- rd(id, "pf", p); lo <- rd(id, "lo", p); up <- rd(id, "up", p)
  intr <- as.logical(man$intercept[i]); alpha <- man$alpha[i]
  nw <- 0L
  fitw <- function(...) withCallingHandlers(
    glmnet(X, y, family = "binomial", weights = w, alpha = alpha, penalty.factor = pf,
           lower.limits = lo, upper.limits = up, intercept = intr, ...),
    warning = function(cnd) { nw <<- nw + 1L; invokeRestart("muffleWarning") })
  ulam <- file.path(d, paste0("lam_", id, ".bin"))
  f1 <- if (file.exists(ulam)) fitw(thresh = 1e-7, lambda = readBin(ulam, "double", n = 1e4, endian = "little")) else fitw(thresh = 1e-7)
  lam <- f1$lambda
  f2 <- fitw(thresh = 1e-16, lambda = lam)
  f3 <- fitw(thresh = 1e-7, lambda = lam)
  wr(lam, id, "lambda")
  wr(as.matrix(coef(f1)), id, "coef_def")
  wr(as.matrix(coef(f2)), id, "coef_tight")
  wr(as.matrix(coef(f3)), id, "coef_def_user")
  wr(f1$dev.ratio, id, "devratio_def"); wr(f2$dev.ratio, id, "devratio_tight")
  wr(c(f1$nulldev, f2$nulldev, f1$npasses, f2$npasses, nw, length(lam)), id, "meta")
}
cat("done", nrow(man), "\n")
