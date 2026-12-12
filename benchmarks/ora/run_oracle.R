# Synthetic markers only. R 4.6.2 / clusterProfiler 4.22.0 (enrichit 0.2.7) /
# OrgDb 3.24.6 / GO.db 3.24.0. Two modes:
# * go:   GO cases, Wang matrix and versions, no network; writes the committed fixtures
#         (tests/fixtures/ora/fixture).
# * kegg: KEGG cases, live: clusterProfiler downloads KEGG membership/names from
#         rest.kegg.jp and its category table from the YuLab server at call time. Used by
#         the opt-in online test tests/stats/test_kegg_online_oracle.py; also writes the category
#         table R used (kegg_category.tsv). KEGG data are not committed.
# Usage (repository root): Rscript --vanilla run_oracle.R <out dir> <R wrapper> <go|kegg>
args <- commandArgs(trailingOnly=TRUE)
out <- args[1]; source_path <- args[2]; run_mode <- args[3]
stopifnot(run_mode %in% c('go','kegg'))
dir.create(out,recursive=TRUE,showWarnings=FALSE)
suppressPackageStartupMessages(library(clusterProfiler))
stopifnot(as.character(packageVersion('clusterProfiler')) == '4.22.0',
          as.character(packageVersion('enrichit')) == '0.2.7')
source(source_path)
read_tsv <- function(path) read.delim(path,colClasses='character',quote='',check.names=FALSE)
write_tsv <- function(x, name) {
  con <- gzfile(file.path(out,paste0(name,'.tsv.gz')),'wt')
  on.exit(close(con))
  write.table(x,con,sep='\t',quote=FALSE,row.names=FALSE,na='NA')
}
markers <- read.delim('tests/fixtures/ora/markers.tsv',stringsAsFactors=FALSE)
universe <- read_tsv('tests/fixtures/ora/fixture/hsa_universe.tsv')$symbol
cases <- list(
  list('hsa','kegg','all'),list('hsa','kegg','significant'),
  list('mmu','kegg','all'),list('mmu','kegg','significant'),
  list('hsa','go','all'),list('hsa','go','significant'),list('hsa','go','simplified'),
  list('hsa','kegg','universe'),list('hsa','go','universe'),list('hsa','go','mf'))
cases <- Filter(function(case) (case[[2]] == 'kegg') == (run_mode == 'kegg'), cases)
if (run_mode == 'kegg') write.table(clusterProfiler:::kegg_category_data(), file.path(out,'kegg_category.tsv'),
                                    sep='\t',quote=FALSE,row.names=FALSE,na='NA')
log <- character()
for (case in cases) {
  org <- case[[1]]; db <- case[[2]]; mode <- case[[3]]
  name <- paste(org,db,mode,sep='_')
  cat(name,'\n'); flush.console()
  w <- character()
  result <- withCallingHandlers(
    run_overrepresentation_analysis(markers[markers$organism==org,],pathway_database=db,organism=org,
      simplify_go=mode=='simplified',ontology=if (mode=='mf') 'MF' else 'BP',
      universe_genes=if (mode=='universe') universe else NULL,
      p_value_cutoff=if (mode %in% c('all','universe')) 1 else .05,
      q_value_cutoff=if (mode %in% c('all','universe')) 1 else .05),
    warning=function(c) {w <<- c(w,conditionMessage(c)); invokeRestart('muffleWarning')})
  log <- c(log,paste0(name,'\t',unique(w)))
  write_tsv(result,name)
}
writeLines(log,file.path(out,'warnings.txt'))
if (run_mode == 'go') {
  go <- read.delim(gzfile(file.path(out,'hsa_go_significant.tsv.gz')))
  ids <- unique(head(go$ID,40))
  sim <- GOSemSim::mgoSim(ids,ids,semData=GOSemSim::godata(ont='BP'),measure='Wang',combine=NULL)
  write_tsv(data.frame(ID=rownames(sim),sim,check.names=FALSE),'wang')
  writeLines(c(paste('R',paste(R.version$major,R.version$minor,sep='.')),
   vapply(c('clusterProfiler','enrichit','GOSemSim','qvalue','org.Hs.eg.db','org.Mm.eg.db','GO.db'),
   function(p) paste(p,packageVersion(p)),character(1))),file.path(out,'versions.txt'))
  cat('ORA R oracle complete\n')
}
