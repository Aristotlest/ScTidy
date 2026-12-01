# Oracle for select_pyscenic_elastic_net(backend='glmnet'): runs the R
# function from r_scripts (glmnet::cv.glmnet one-vs-rest, sample-grouped folds)
# on a synthetic AUC matrix and exports inputs plus fold ids and outputs.
# Run: Rscript --vanilla exporter.R <fixture_dir> <r_scripts_dir>
args <- commandArgs(TRUE); out <- args[1]; rdir <- args[2]
dir.create(out, showWarnings = FALSE, recursive = TRUE)
suppressPackageStartupMessages({library(glmnet); library(jsonlite)})
source(file.path(rdir, "analyze_pyscenic_modules.R"))
source(file.path(rdir, "select_pyscenic_elastic_net.R"))
fmt <- function(x) ifelse(is.na(x), "NA", sprintf("%.17g", x))
wt <- function(d, f) write.table(d, file.path(out, f), sep = "\t", quote = FALSE,
                                 row.names = FALSE, na = "NA")

set.seed(7)
n_samp <- 6L; per <- 30L; n <- n_samp * per
cells <- sprintf("c%03d", seq_len(n))                 # already barcode-sorted
sample <- rep(sprintf("S%d", seq_len(n_samp)), each = per)
group <- rep(rep(c("G1", "G2", "G3"), times = c(12L, 10L, 8L)), n_samp)
p <- 8L
regs <- sprintf("Reg%02d", seq_len(p))
x <- matrix(rgamma(n * p, 4, 40), n, p, dimnames = list(cells, regs))
x[group == "G1", 1] <- x[group == "G1", 1] + 0.08
x[group == "G2", 2] <- x[group == "G2", 2] + 0.06
x[group == "G3", 3] <- x[group == "G3", 3] + 0.05
x[group == "G3", 4] <- x[group == "G3", 4] - 0.03
x <- pmax(x, 0)
x <- cbind(x, Const = 0.25)                         # constant regulon
sample_shift <- rep(rnorm(n_samp, 0, 0.01), each = per)
x[, 5] <- pmax(x[, 5] + sample_shift, 0)            # sample-structured noise
meta <- data.frame(celltype = group, orig.ident = sample, row.names = cells,
                   stringsAsFactors = FALSE)
wt(data.frame(cell = cells, celltype = group, orig.ident = sample,
              apply(x, 2, fmt), check.names = FALSE), "data.tsv")

cases <- list(
  balanced_1se = list(lambda_choice = "lambda.1se", class_balance = TRUE, seed = 123L),
  unbalanced_min = list(lambda_choice = "lambda.min", class_balance = FALSE, seed = 11L))
prov <- list(R = R.version.string, glmnet = as.character(packageVersion("glmnet")),
             cases = list())
for (nm in names(cases)) {
  cs <- cases[[nm]]
  res <- select_pyscenic_elastic_net(
    list(auc_matrix = t(x)), cell_type_column = "celltype", cell_metadata = meta,
    sample_column = "orig.ident", alpha = 0.5, nfolds = 3L, n_repeats = 3L,
    lambda_choice = cs$lambda_choice, min_selection_frequency = 0.5,
    random_seed = cs$seed, class_balance = cs$class_balance)
  df <- res$df
  wt(data.frame(regulon = df$regulon, cell_group = as.character(df$cell_group),
                enet_coef = fmt(df$enet_coef),
                enet_selection_frequency = fmt(df$enet_selection_frequency),
                enet_n_nonzero = df$enet_n_nonzero, enet_selected = df$enet_selected,
                enet_direction = df$enet_direction, enet_constant = df$enet_constant,
                enet_reason = df$enet_reason), paste0(nm, "_df.tsv"))
  cv <- res$cv_summary
  wt(data.frame(cell_group = cv$cell_group, enet_repeat = cv$enet_repeat,
                enet_lambda = fmt(cv$enet_lambda), enet_deviance = fmt(cv$enet_deviance),
                enet_deviance_sd = fmt(cv$enet_deviance_sd)), paste0(nm, "_cv.tsv"))
  rc <- res$repeat_coefficients
  wt(data.frame(cell_group = rc$cell_group, enet_repeat = rc$enet_repeat,
                regulon = rc$regulon, enet_coef = fmt(rc$enet_coef)),
     paste0(nm, "_repeat_coef.tsv"))
  fa <- res$fold_assignments
  wt(fa[, c("enet_targetgroup", "enet_repeat", "enet_cell_id", "enet_sample_id",
            "enet_fold")], paste0(nm, "_folds.tsv"))
  prov$cases[[nm]] <- c(cs, list(n_selected = sum(df$enet_selected),
                                 group_levels = res$settings$column_levels))
}
writeLines(toJSON(prov, auto_unbox = TRUE, pretty = TRUE), file.path(out, "provenance.json"))
cat("done\n")
