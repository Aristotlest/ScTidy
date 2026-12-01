# Oracle for _glmnet_binomial: glmnet glmnet()/cv.glmnet() binomial (fixture: glmnet 5.2, R 4.6.2).
# Run: Rscript --vanilla exporter.R <fixture_dir>
args <- commandArgs(TRUE); out <- args[1]
dir.create(out, showWarnings = FALSE, recursive = TRUE)
suppressPackageStartupMessages({library(glmnet); library(jsonlite)})
fmt <- function(x) ifelse(is.na(x), "NA", sprintf("%.17g", x))
wt <- function(d, f) write.table(d, file.path(out, f), sep = "\t", quote = FALSE, row.names = FALSE)
make <- function(seed, n, p, prev, signal) {
  set.seed(seed)
  x <- matrix(rgamma(n * p, 2, 20), n, p, dimnames = list(NULL, sprintf("R%02d", seq_len(p))))
  eta <- -1.5 + as.vector(x[, seq_len(min(3, p)), drop = FALSE] %*% signal[seq_len(min(3, p))])
  y <- as.integer(runif(n) < plogis(eta + qlogis(prev) + 1.5))
  list(x = x, y = y)
}
cases <- list(
  balanced = c(make(21, 180, 10, 0.2, c(12, -8, 5)), list(alpha = 0.5, balance = TRUE, nfolds = 5)),
  lasso = c(make(22, 120, 6, 0.4, c(10, 6, -6)), list(alpha = 1, balance = FALSE, nfolds = 3)),
  wide = c(make(23, 40, 60, 0.5, c(15, -10, 8)), list(alpha = 0.5, balance = TRUE, nfolds = 4)))
for (nm in names(cases)) {
  cs <- cases[[nm]]; y <- cs$y; n <- length(y)
  w <- if (cs$balance) { r <- ifelse(y == 1L, 1 / sum(y == 1L), 1 / sum(y == 0L)); r / mean(r) } else rep(1, n)
  set.seed(100 + nchar(nm))
  foldid <- integer(n)
  for (cls in 0:1) { idx <- which(y == cls); idx <- idx[sample.int(length(idx))]
    foldid[idx] <- rep(seq_len(cs$nfolds), length.out = length(idx)) }
  wt(data.frame(y = y, w = fmt(w), foldid = foldid, apply(cs$x, 2, fmt), check.names = FALSE),
     paste0(nm, "_data.tsv"))
  fit <- glmnet(cs$x, y, family = "binomial", alpha = cs$alpha, weights = w, standardize = TRUE)
  wt(data.frame(lambda = fmt(fit$lambda), a0 = fmt(fit$a0), dev_ratio = fmt(fit$dev.ratio),
                df = fit$df, apply(t(as.matrix(fit$beta)), 2, fmt), check.names = FALSE),
     paste0(nm, "_path.tsv"))
  cv <- cv.glmnet(cs$x, y, family = "binomial", alpha = cs$alpha, weights = w, foldid = foldid,
                  type.measure = "deviance", standardize = TRUE)
  wt(data.frame(lambda = fmt(cv$lambda), cvm = fmt(cv$cvm), cvsd = fmt(cv$cvsd), nzero = cv$nzero),
     paste0(nm, "_cv.tsv"))
  co <- function(s) fmt(as.numeric(coef(cv, s = s)))
  wt(data.frame(term = c("(Intercept)", colnames(cs$x)), lambda_min = co("lambda.min"),
                lambda_1se = co("lambda.1se")), paste0(nm, "_coef.tsv"))
  writeLines(toJSON(list(lambda_min = fmt(cv$lambda.min), lambda_1se = fmt(cv$lambda.1se),
                         nulldev = fmt(fit$nulldev), npasses = fit$npasses),
                    auto_unbox = TRUE), file.path(out, paste0(nm, "_meta.json")))
}
writeLines(toJSON(list(glmnet = as.character(packageVersion("glmnet")), R = R.version.string,
                       control = glmnet.control()), auto_unbox = TRUE), file.path(out, "versions.json"))
