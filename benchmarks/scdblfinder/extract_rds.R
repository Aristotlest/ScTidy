#!/usr/bin/env Rscript
suppressPackageStartupMessages({library(Matrix); library(jsonlite)})
args <- commandArgs(trailingOnly=TRUE)
if(length(args)!=3) stop('usage: Rscript extract_rds.R INPUT.rds OUTPUT_DIR DATASET_ID')
infile<-args[1]; outdir<-args[2]; id<-args[3]
obj<-readRDS(infile)
if(!is.list(obj)||length(obj)<2) stop('expected RDS list with counts [[1]] and labels [[2]]')
x<-obj[[1]]; lab<-obj[[2]]
if(!inherits(x,'dgCMatrix')) stop('counts [[1]] must be dgCMatrix')
if(!is.character(lab)||length(lab)!=ncol(x)) stop('labels [[2]] must be character vector matching matrix columns')
if(is.null(rownames(x))||is.null(colnames(x))) stop('original gene and cell IDs required; positional fabrication forbidden')
if(anyDuplicated(rownames(x))||anyDuplicated(colnames(x))) stop('duplicate axis IDs')
if(any(!is.finite(x@x))||any(x@x<0)||any(x@x!=floor(x@x))) stop('counts must be finite nonnegative integers')
if(is.null(names(lab))) {
 if(length(lab)!=ncol(x)) stop('unnamed label length mismatch')
 names(lab)<-colnames(x); align<-'unnamed labels aligned by native same-RDS column order; positional correspondence limitation'
} else {
 if(anyDuplicated(names(lab))) stop('duplicate label names')
 if(!setequal(names(lab),colnames(x))) stop('named labels must match exact cell ID set')
 lab<-lab[match(colnames(x),names(lab))]; align<-'named labels strictly matched to original matrix cell IDs'
}
# Preserve all count cells; non-whitelisted labels remain unknown for evaluation only.
raw<-as.character(lab); truth<-ifelse(raw=='doublet','doublet',ifelse(raw=='singlet','singlet',NA_character_))
dir.create(outdir,recursive=TRUE,showWarnings=FALSE)
writeMM(x,file.path(outdir,'counts.genes_by_cells.mtx'))
writeLines(enc2utf8(rownames(x)),file.path(outdir,'gene_ids.tsv'),useBytes=TRUE)
writeLines(enc2utf8(colnames(x)),file.path(outdir,'cell_ids.tsv'),useBytes=TRUE)
write.table(data.frame(cell_id=colnames(x),raw_label=raw,truth=truth),file.path(outdir,'labels.tsv'),sep='\t',row.names=FALSE,quote=TRUE,na='')
meta<-list(dataset_id=id,input=basename(infile),input_sha256=system2('sha256sum',shQuote(infile),stdout=TRUE),n_genes=nrow(x),n_cells=ncol(x),raw_label_counts=as.list(table(raw,useNA='ifany')),truth_counts=as.list(table(truth,useNA='ifany')),alignment=align,unknown_labels=sort(unique(raw[!raw%in%c('singlet','doublet')])),matrix_orientation='genes x cells')
write(toJSON(meta,auto_unbox=TRUE,pretty=TRUE,null='null'),file.path(outdir,'extract-metadata.json'))
