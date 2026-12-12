# R oracle for sctidy/_r/qvalue.py and sctidy/_r/smooth_spline.py.
#
# Run (R 4.6.2 trial env, qvalue 2.46.0, enrichit 0.2.7):
#   OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
#     "$SCTIDY_RSCRIPT" --vanilla \
#     benchmarks/qvalue/exporter.R <outdir>
# then copy <outdir>/* to tests/fixtures/qvalue/fixture/.
#
# Synthetic p-value vectors only. Outputs (tab-separated, numbers as %.17g):
#   versions.tsv  R / qvalue / enrichit / BLAS
#   cases.tsv     case, p (';'-joined, NA/NaN/Inf tokens)
#   result.tsv    case, cascade step used by enrichit:::calculate_qvalue, warnings, messages
#   qvalues.tsv   case, q (';'-joined) from enrichit:::calculate_qvalue
#   steps.tsv     each cascade step evaluated on its own: status, pi0, pi0.lambda, pi0.smooth,
#                 qvalues (only n <= 50, size), error, warnings
#   seqs.tsv      seq(from, to, by) values
#   splines.tsv   smooth.spline(x, y, df) fits: df, lambda, spar, crit, iter, ratio, fitted, coef
suppressPackageStartupMessages({ library(qvalue) })
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 1L)
out <- args[[1L]]
dir.create(out, showWarnings = FALSE, recursive = TRUE)

fmt <- function(x) {
  s <- sprintf("%.17g", x)
  s[is.na(x) & !is.nan(x)] <- "NA"
  s[is.nan(x)] <- "NaN"
  s
}
join <- function(x) if (is.null(x)) "" else paste(fmt(x), collapse = ";")
clean <- function(s) gsub("[\t\n]", " ", s)

## ---- cases -----------------------------------------------------------------
mix <- function(seed, n0, n1, a = 0.2, b = 10) { set.seed(seed); c(runif(n0), rbeta(n1, a, b)) }
cases <- list()
cases$mix_n2    <- mix(101, 1, 1)
cases$mix_n3    <- mix(102, 2, 1)
cases$mix_n4    <- mix(103, 3, 1)
cases$mix_n10   <- mix(104, 7, 3)
cases$mix_n20   <- mix(4, 14, 6)
cases$mix_n50   <- mix(105, 35, 15)
cases$mix_n200  <- mix(3, 120, 80)            # smoother pi0 < 1
cases$mix_n1000 <- mix(106, 700, 300, 0.3, 8)
set.seed(5);   cases$uniform200 <- runif(200)  # smoothed pi0 > 1 -> 1
set.seed(107); cases$max_eq_095 <- c(runif(30) * 0.9, 0.95)
set.seed(107); cases$max_below_095 <- c(runif(30) * 0.9, 0.95 - 1e-12)
set.seed(108); cases$max_eq_090 <- c(runif(25) * 0.85, 0.9)
set.seed(108); cases$max_below_090 <- c(runif(25) * 0.85, 0.9 - 1e-12)
set.seed(109); cases$on_lambda_grid <- c(0.05, 0.1, 0.15, 0.3, 0.35, 0.5, 0.7, 0.95, 0.95, runif(20) * 0.04)
cases$ties <- rep(c(0.01, 0.2, 0.5, 0.97), each = 5)
cases$zeros_ones <- c(0, 0, 1, 1)
cases$all_half <- rep(0.5, 10)
cases$high4 <- c(0.96, 0.97, 0.98, 0.99)
set.seed(11);  cases$smooth_neg <- c(runif(199) * 0.6, 0.96)     # smoothed pi0 <= 0
cases$all_zero <- c(0, 0, 0)
cases$all_one <- c(1, 1)
cases$singleton <- 0.01
cases$singleton_high <- 0.97
cases$all_below_005 <- c(1e-10, 1e-8, 1e-6, 1e-5, 1e-4, 0.001, 0.002, 0.01, 0.02, 0.04)
set.seed(110); cases$with_invalid <- c(NA, 0.2, -0.1, 1.5, Inf, NaN, mix(111, 30, 10))
cases$invalid_only <- c(NA, -1, 2)
cases$empty <- numeric(0)
cases$small3 <- c(0.001, 0.2, 0.9)
cases$small5 <- c(1e-6, 0.003, 0.04, 0.3, 0.8)

steps <- list(
  smoother = list(),
  `bootstrap_0.05` = list(lambda = 0.05, pi0.method = "bootstrap"),
  bootstrap_seq0_0.9 = list(lambda = seq(0, 0.9, 0.05), pi0.method = "bootstrap"),
  bootstrap_seq0_0.95 = list(lambda = seq(0, 0.95, 0.05), pi0.method = "bootstrap"))

spline_row <- function(set, x, y, df) {
  ss <- smooth.spline(x, y, df = df)
  data.frame(set = set, df_target = fmt(df), df = fmt(ss$df), lambda = fmt(ss$lambda),
             spar = fmt(ss$spar), crit = fmt(ss$crit), iter = ss$iparms[["iter"]],
             ratio = fmt(ss$ratio), x = join(x), y = join(y),
             fitted = join(predict(ss, x)$y), coef = join(ss$fit$coef))
}

res_rows <- list(); q_rows <- list(); step_rows <- list(); spl_rows <- list()
for (nm in names(cases)) {
  p <- cases[[nm]]
  ws <- character(); ms <- character()
  q <- withCallingHandlers(enrichit:::calculate_qvalue(p),
    warning = function(w) { ws <<- c(ws, conditionMessage(w)); invokeRestart("muffleWarning") },
    message = function(m) { ms <<- c(ms, conditionMessage(m)); invokeRestart("muffleMessage") })
  ok <- is.finite(p) & !is.na(p) & p >= 0 & p <= 1
  pv <- p[ok]
  used <- if (length(p) == 0) "empty" else if (length(pv) == 0) "no_valid" else
    if (all(pv == 1)) "all_one" else if (all(pv == 0)) "all_zero" else NA
  if (is.na(used)) {
    used <- "failed"
    for (st in names(steps)) {
      sw <- character()
      r <- withCallingHandlers(
        tryCatch(do.call(qvalue::qvalue, c(list(pv), steps[[st]])), error = function(e) e),
        warning = function(w) { sw <<- c(sw, conditionMessage(w)); invokeRestart("muffleWarning") })
      if (inherits(r, "qvalue")) {
        if (used == "failed") used <- st
        step_rows[[length(step_rows) + 1L]] <- data.frame(case = nm, step = st, status = "ok",
          pi0 = fmt(r$pi0), pi0_lambda = join(r$pi0.lambda), pi0_smooth = join(r$pi0.smooth),
          qvalues = if (length(pv) <= 50L) join(r$qvalues) else "", error = "", warnings = clean(paste(sw, collapse = "|")))
        if (st == "smoother")
          spl_rows[[length(spl_rows) + 1L]] <- spline_row(paste0("pi0_", nm), r$lambda, r$pi0.lambda, 3)
      } else {
        step_rows[[length(step_rows) + 1L]] <- data.frame(case = nm, step = st, status = "error",
          pi0 = "", pi0_lambda = "", pi0_smooth = "", qvalues = "",
          error = clean(conditionMessage(r)), warnings = clean(paste(sw, collapse = "|")))
      }
    }
  }
  res_rows[[nm]] <- data.frame(case = nm, n = length(p), step = used,
                               warnings = clean(paste(ws, collapse = "|")),
                               messages = clean(paste(sub("\n$", "", ms), collapse = "|")))
  q_rows[[nm]] <- data.frame(case = nm, q = join(q))
}

## direct smooth.spline sets (unweighted, unique sorted x, df given)
lam19 <- seq(0.05, 0.95, 0.05)
set.seed(201); spl_rows[[length(spl_rows) + 1L]] <- spline_row("sin19_df3", lam19, sin(6 * lam19) + rnorm(19, sd = 0.2), 3)
set.seed(202); spl_rows[[length(spl_rows) + 1L]] <- spline_row("x10_df5", 1:10, rnorm(10), 5)
set.seed(203); spl_rows[[length(spl_rows) + 1L]] <- spline_row("x6_df2.5", c(0, 0.1, 0.3, 0.35, 0.8, 1.2), runif(6), 2.5)
set.seed(204); spl_rows[[length(spl_rows) + 1L]] <- spline_row("x4_df3", c(-2, -1, 0.5, 3), rnorm(4), 3)
set.seed(205); xx <- sort(runif(45, 0, 100)); spl_rows[[length(spl_rows) + 1L]] <- spline_row("x45_df8", xx, log1p(xx) + rnorm(45, sd = 0.3), 8)
spl_rows[[length(spl_rows) + 1L]] <- spline_row("linear19_df3", lam19, 2 - lam19, 3)

wt <- function(df, f) write.table(df, file.path(out, f), sep = "\t", quote = FALSE, row.names = FALSE)
wt(data.frame(case = names(cases), p = vapply(cases, join, "")), "cases.tsv")
wt(do.call(rbind, res_rows), "result.tsv")
wt(do.call(rbind, q_rows), "qvalues.tsv")
wt(do.call(rbind, step_rows), "steps.tsv")
wt(do.call(rbind, spl_rows), "splines.tsv")
seqs <- list(c(0.05, 0.95, 0.05), c(0, 0.9, 0.05), c(0, 0.95, 0.05), c(0.1, 0.8, 0.1),
             c(1, 0, -0.1), c(0.2, 0.9, 0.07), c(-1, 2, 0.3))
wt(data.frame(from = fmt(sapply(seqs, `[`, 1)), to = fmt(sapply(seqs, `[`, 2)), by = fmt(sapply(seqs, `[`, 3)),
              values = vapply(seqs, function(s) join(seq(s[1], s[2], s[3])), "")), "seqs.tsv")
wt(data.frame(item = c("R", "qvalue", "enrichit", "BLAS"),
              version = c(R.version.string, as.character(packageVersion("qvalue")),
                          as.character(packageVersion("enrichit")), extSoftVersion()[["BLAS"]])),
   "versions.tsv")
cat("wrote", out, "\n")
