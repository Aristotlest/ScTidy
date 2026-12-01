suppressPackageStartupMessages({library(Matrix);library(SingleCellExperiment);library(scDblFinder);library(BiocParallel)})
a<-commandArgs(TRUE); z<-jsonlite::fromJSON(a[1]); x<-readMM(z$matrix); x<-Matrix::t(x); rownames(x)<-z$feature_ids; colnames(x)<-z$cell_ids
sce<-SingleCellExperiment(list(counts=x)); set.seed(as.integer(z$seed)); register(SerialParam()); sce<-scDblFinder(sce, clusters=NULL, BPPARAM=SerialParam())
write.csv(data.frame(cell_id=colnames(sce),score=colData(sce)$scDblFinder.score,class=as.character(colData(sce)$scDblFinder.class)),a[2],row.names=FALSE,na='')
