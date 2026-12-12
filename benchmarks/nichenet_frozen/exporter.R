# Frozen NicheNet tables for tests/communication/test_sc_nichenet.py: nichenetr 2.2.1.1
# nichenet_seuratobj_aggregate() defaults (receiver Tcell, condition stim vs
# ctrl) and generate_info_tables() + generate_prioritization_tables()
# (case_control, default weights, senders Bcell/Mono), with the code and
# settings of the live oracle tests/communication/test_sc_nichenet_r_oracle.py.
# Run with the reference Rscript (SCTIDY_RSCRIPT; R 4.6.2, Seurat 6.0.1):
#   python -B generate_inputs.py <input_dir>
#   Rscript --vanilla exporter.R <input_dir> <fixture_dir>
# Writes expected_default_ligand_activities.csv,
# expected_prioritization_default.csv and versions.json.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2) stop("usage: Rscript --vanilla exporter.R <input_dir> <fixture_dir>")
inp <- args[1]; out <- args[2]
dir.create(out, showWarnings = FALSE, recursive = TRUE)
suppressPackageStartupMessages({library(Seurat); library(nichenetr); library(dplyr); library(tidyr)
  library(Matrix); library(jsonlite)})
options(Seurat.presto.wilcox.msg = FALSE, warn = 1)
num <- function(df) { df <- as.data.frame(df)
  for (c in names(df)) if (is.double(df[[c]])) df[[c]] <- ifelse(is.na(df[[c]]), NA, sprintf("%.17g", df[[c]]))
  df }
w <- function(df, name) write.csv(num(df), file.path(out, name), row.names = FALSE, na = "NA")

x <- readMM(file.path(inp, "data.mtx")); x <- as(x, "CsparseMatrix")
genes <- readLines(file.path(inp, "genes.txt")); meta <- read.csv(file.path(inp, "obs.csv"), row.names = 1)
dimnames(x) <- list(genes, rownames(meta))
obj <- CreateSeuratObject(counts = x, meta.data = meta)
LayerData(obj, assay = "RNA", layer = "data") <- x
obj$celltype <- factor(obj$celltype, levels = c("Bcell", "Mono", "Tcell"))
Idents(obj) <- obj$celltype

ltm <- as.matrix(read.csv(file.path(inp, "ligand_target_matrix.csv"), row.names = 1, check.names = FALSE))
lr_network <- as_tibble(read.csv(file.path(inp, "lr_network.csv"), stringsAsFactors = FALSE, check.names = FALSE))
lr_sig <- as_tibble(read.csv(file.path(inp, "lr_sig.csv"), stringsAsFactors = FALSE, check.names = FALSE))
weighted_networks <- list(lr_sig = lr_sig, gr = lr_sig[0, ])

res <- nichenet_seuratobj_aggregate(seurat_obj = obj, receiver = "Tcell", condition_colname = "condition",
  condition_oi = "stim", condition_reference = "ctrl", ligand_target_matrix = ltm, lr_network = lr_network,
  weighted_networks = weighted_networks, verbose = FALSE)
w(res$ligand_activities, "expected_default_ligand_activities.csv")

expressed_receptors <- intersect(unique(lr_network$to), get_expressed_genes("Tcell", obj, 0.10))
potential <- res$ligand_activities$test_ligand
lr_f <- lr_network %>% filter(from %in% potential & to %in% expressed_receptors) %>% select(from, to)
info <- generate_info_tables(obj, celltype_colname = "celltype", senders_oi = c("Bcell", "Mono"),
  receivers_oi = "Tcell", lr_network_filtered = lr_f, condition_colname = "condition",
  condition_oi = "stim", condition_reference = "ctrl", scenario = "case_control")
p_default <- generate_prioritization_tables(info$sender_receiver_info, info$sender_receiver_de,
  res$ligand_activities, info$lr_condition_de, scenario = "case_control")
w(p_default, "expected_prioritization_default.csv")

pkgs <- c("nichenetr", "Seurat", "SeuratObject", "dplyr", "tidyr", "Matrix", "presto", "limma")
v <- lapply(pkgs, function(p) if (requireNamespace(p, quietly = TRUE)) as.character(packageVersion(p)) else NA)
names(v) <- pkgs
writeLines(toJSON(c(list(R = R.version.string), v), auto_unbox = TRUE, pretty = TRUE),
           file.path(out, "versions.json"))
cat("done\n")
