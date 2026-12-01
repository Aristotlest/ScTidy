# Explicit developer build input, not called by the installed Python runtime.
# R 4.6.2 / Bioconductor 3.24: GOSemSim 2.40 gotbl (Wang graph, original row
# order) and GO.db ancestor counts. clusterProfiler 4.22 kegg_category_data()
# downloads its table from the YuLab server at call time, so KEGG categories are not exported here.
args <- commandArgs(trailingOnly=TRUE)
stopifnot(length(args) == 1L)
dir.create(args[1], recursive=TRUE, showWarnings=FALSE)
pkgs <- c('clusterProfiler','GOSemSim','GO.db','org.Hs.eg.db','org.Mm.eg.db')
for (p in pkgs) stopifnot(requireNamespace(p, quietly=TRUE))
write.table(GOSemSim:::ensure_gotbl_cached(),file.path(args[1],'wang_graph.tsv'),
            sep='\t',quote=FALSE,row.names=FALSE)
for (ont in c('BP','MF','CC')) {
  anc <- GOSemSim:::getAncestors(ont)
  write.table(data.frame(ID=names(anc),n=lengths(anc)),file.path(args[1],paste0(ont,'_ancestors.tsv')),
              sep='\t',quote=FALSE,row.names=FALSE)
}
writeLines(vapply(pkgs,function(p) paste(p,packageVersion(p)),character(1)),
           file.path(args[1],'versions.txt'))
