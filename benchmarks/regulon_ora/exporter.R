# Oracle for sc_regulon_annotation.annotate_pyscenic_regulons_go_kegg: the project R
# function annotate_pyscenic_regulons() on synthetic regulons of real gene names
# (no research data). R 4.6.2 / clusterProfiler 4.22.0 (enrichit 0.2.7) / OrgDb 3.24.6 /
# GO.db 3.24.0. Two modes over the same cases:
# * go:   GO enrichment types only, no network; writes the committed fixtures
#         (tests/fixtures/regulon_ora/fixture).
# * kegg: KEGG only, live: clusterProfiler downloads KEGG membership/names from
#         rest.kegg.jp and its category table from the YuLab server at call time. Used by
#         the opt-in online test tests/stats/test_kegg_online_oracle.py; also writes the
#         category table R used (kegg_category.tsv). KEGG data are not committed.
# Run: Rscript --vanilla exporter.R <out dir> <R source> <go|kegg>
args <- commandArgs(TRUE)
out <- args[1]; src <- args[2]; mode <- args[3]
stopifnot(mode %in% c("go", "kegg"))
dir.create(out, showWarnings = FALSE, recursive = TRUE)
suppressPackageStartupMessages({library(clusterProfiler); library(org.Mm.eg.db)
  library(org.Hs.eg.db); library(dplyr); library(tidyr)})
stopifnot(as.character(packageVersion("clusterProfiler")) == "4.22.0",
          as.character(packageVersion("enrichit")) == "0.2.7")
source(src)
fmt <- function(x) ifelse(is.na(x), "NA", sprintf("%.17g", x))
put <- function(x, name) write.table(x, file.path(out, name), sep = "\t", quote = FALSE,
                                     row.names = FALSE, na = "NA")
long <- function(x) data.frame(regulon = rep(names(x), lengths(x)), gene = unlist(x, use.names = FALSE))

mouse <- list(
  Tcell_TF = c("Cd3e", "Cd3d", "Cd3g", "Cd4", "Cd8a", "Lck", "Zap70", "Lat", "Itk", "Cd28",
               "Cd247", "Il2ra", "Il7r", "Cd2", "Cd5", "Cd6"),
  Ribo_TF = c("Rpl3", "Rpl4", "Rpl5", "Rpl6", "Rpl7", "Rpl8", "Rps3", "Rps5", "Rps6", "Rps8",
              "Rps11", "Rps13", "Rpl10", "Rpl11"),
  Cycle_TF = c("Mki67", "Top2a", "Ccnb1", "Cdk1", "Bub1", "Aurka", "Aurkb", "Plk1", "Cenpf",
               "Ccna2", "Cdc20", "Kif11", "Ccnb2", "Bub1b"),
  Tiny_TF = c("Actb", "Gapdh", "Cd3e", "Lck"),
  Mixed_TF = c("Alb", "Ins1", "Myh6", "Sftpc", "Krt14", "Pax6", "Not_A_Gene_1", "Hbb-bs",
               "Ttn", "Col1a1"))
human <- list(
  IFN_TF = c("ISG15", "IFIT1", "IFIT2", "IFIT3", "MX1", "MX2", "OAS1", "OAS2", "OAS3", "IRF7",
             "STAT1", "IFI6", "RSAD2", "IFI44L"),
  Bcell_TF = c("CD19", "MS4A1", "CD79A", "CD79B", "PAX5", "CD22", "BLK", "BLNK", "CR2",
               "FCRL1", "TNFRSF13C"))
conv <- function(type) lapply(mouse[c("Tcell_TF", "Cycle_TF")], function(g) {
  m <- suppressMessages(AnnotationDbi::select(org.Mm.eg.db, keys = g, keytype = "SYMBOL", columns = type))
  unique(m[[type]][!is.na(m[[type]])])
})
entrez <- conv("ENTREZID")
ensembl <- conv("ENSEMBL")
# One unmapped Ensembl ID sends enrichGO(keyType = "ENSEMBL") down the hybrid path.
ensembl_hybrid <- ensembl
ensembl_hybrid$Tcell_TF <- c(ensembl_hybrid$Tcell_TF, "ENSMUSG09999999999")
inputs <- list(mouse = mouse, human = human, entrezid = entrez, ensembl = ensembl,
               ensembl_hybrid = ensembl_hybrid)
for (nm in names(inputs)) put(long(inputs[[nm]]), paste0(nm, "_regulons.tsv"))

cases <- list(
  mouse = list("mouse", list(organism = "mouse", enrichment_type = c("GO_BP", "GO_MF", "GO_CC", "KEGG"),
                             top_n_terms = 3)),
  mouse_loose = list("mouse", list(organism = "mouse", regulon_names = c("Cycle_TF", "Mixed_TF", "Tcell_TF"),
                                   enrichment_type = c("GO_BP", "KEGG"), pvalue_cutoff = 1, qvalue_cutoff = 1,
                                   top_n_terms = 5, min_target_genes = 10)),
  human = list("human", list(organism = "human", enrichment_type = c("GO_BP", "GO_CC", "KEGG"), top_n_terms = 4)),
  entrezid = list("entrezid", list(organism = "mouse", enrichment_type = c("GO_BP", "GO_MF", "KEGG"),
                                   gene_id_type = "ENTREZID", top_n_terms = 4)),
  ensembl = list("ensembl", list(organism = "mouse", enrichment_type = c("GO_BP", "GO_MF", "KEGG"),
                                 gene_id_type = "ENSEMBL", top_n_terms = 4)),
  ensembl_hybrid = list("ensembl_hybrid", list(organism = "mouse", enrichment_type = c("GO_BP", "KEGG"),
                                               gene_id_type = "ENSEMBL", top_n_terms = 4)))
keep <- if (mode == "go") function(e) setdiff(e, "KEGG") else function(e) intersect(e, "KEGG")
for (nm in names(cases)) cases[[nm]][[2]]$enrichment_type <- keep(cases[[nm]][[2]]$enrichment_type)
if (mode == "kegg") put(clusterProfiler:::kegg_category_data(), "kegg_category.tsv")
num <- c("RichFactor", "FoldEnrichment", "oddsRatio", "zScore", "pvalue", "p.adjust", "qvalue")
for (nm in names(cases)) {
  cat(nm, "\n"); flush.console()
  w <- character()
  res <- withCallingHandlers(
    do.call(annotate_pyscenic_regulons, c(list(regulon_list = inputs[[cases[[nm]][[1]]]]), cases[[nm]][[2]])),
    warning = function(c) {w <<- c(w, conditionMessage(c)); invokeRestart("muffleWarning")})
  writeLines(w, file.path(out, paste0(nm, "_warnings.txt")))
  a <- as.data.frame(res$regulon_annotation)
  for (cl in c("pvalue", "p.adjust")) a[[cl]] <- fmt(a[[cl]])
  put(a, paste0(nm, "_annotation.tsv"))
  put(as.data.frame(res$regulon_summary), paste0(nm, "_summary.tsv"))
  rows <- list()
  for (et in names(res$full_results)) for (rg in names(res$full_results[[et]])) {
    r <- res$full_results[[et]][[rg]]@result
    for (cl in intersect(num, names(r))) r[[cl]] <- fmt(r[[cl]])
    rows[[length(rows) + 1]] <- data.frame(enrichment_type = et, regulon = rg, r, check.names = FALSE)
  }
  full <- dplyr::bind_rows(rows)
  put(full, paste0(nm, "_full.tsv"))
}
writeLines(c(paste("R", paste(R.version$major, R.version$minor, sep = ".")),
  vapply(c("clusterProfiler", "enrichit", "qvalue", "org.Hs.eg.db", "org.Mm.eg.db", "GO.db"),
         function(p) paste(p, packageVersion(p)), character(1))), file.path(out, "versions.txt"))
cat("regulon oracle complete\n")
