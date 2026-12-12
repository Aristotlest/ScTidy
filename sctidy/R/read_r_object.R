for (pkg in c('Matrix', 'jsonlite')) {
  if (!requireNamespace(pkg, quietly=TRUE)) stop(paste('Missing R dependency:', pkg), call.=FALSE)
}
suppressPackageStartupMessages({library(Matrix);library(jsonlite)})
# In a probe_r_object.R session the arguments and the already loaded input are supplied by the
# caller (a, preloaded); otherwise they come from the command line and the file is read here.
if(!exists('a',inherits=FALSE))a<-commandArgs(TRUE)
pre<-if(exists('preloaded',inherits=FALSE))preloaded else NULL
read_rds<-function()if(!is.null(pre))pre$x else readRDS(inp)
load_rdata<-function(env){if(is.null(pre))return(load(inp,envir=env));for(k in pre$names)assign(k,get(k,pre$e,inherits=FALSE),envir=env);pre$names}
inp<-a[1]; out<-a[2]; fmt<-a[3]; objname<-a[4]; assayarg<-a[5]; orient<-a[6]
seurat_mode <- length(a) >= 7L
if (seurat_mode && !requireNamespace('SeuratObject', quietly=TRUE)) stop('Missing R dependency: SeuratObject', call.=FALSE)
f<-function(s)stop(s,call.=FALSE); cls<-function(x)paste(class(x),collapse='/'); ok<-function(x)if(seurat_mode) inherits(x,'Seurat') else inherits(x,'SingleCellExperiment')||is.matrix(x)||inherits(x,'Matrix')
if (seurat_mode && length(a) >= 8L) {
  batch <- jsonlite::fromJSON(a[8])
  single <- FALSE
  ignored <- character()
  if (fmt == 'rds') {
    container <- read_rds()
    if (inherits(container, 'Seurat')) {
      single <- TRUE
      ns <- batch$single_name
      get_object <- function(k) container
    } else {
      if (!is.list(container) || !length(container)) f('RDS must contain a Seurat or nonempty named Seurat list')
      ns <- names(container)
      if (is.null(ns) || anyNA(ns) || any(!nzchar(trimws(ns))) || anyDuplicated(ns))
        f('Seurat list names must be unique, nonempty and nonmissing')
      if (!all(vapply(container, inherits, logical(1), what='Seurat')))
        f('Nested or mixed Seurat lists are not supported')
      get_object <- function(k) container[[k]]
    }
  } else {
    e <- new.env(parent=baseenv())
    loaded <- load_rdata(e)
    ns <- loaded[vapply(loaded, function(k) inherits(get(k, e, inherits=FALSE), 'Seurat'), logical(1))]
    ignored <- setdiff(loaded, ns)
    get_object <- function(k) get(k, e, inherits=FALSE)
  }
  if (!length(ns)) f('No Seurat objects found')
  if (anyNA(ns) || any(!nzchar(trimws(ns))) || anyDuplicated(ns)) f('Object names must be unique and nonempty')
  if (isTRUE(batch$catalog)) {
    jsonlite::write_json(list(names=unname(as.list(ns)), ignored=unname(as.list(ignored)), single=single),
                        file.path(out, 'manifest.json'), auto_unbox=TRUE)
    quit(save='no', status=0)
  }
  nm <- batch$object
  if (is.null(nm) || !nm %in% ns) f(paste('Selected object not found:', nm))
  x <- get_object(nm)
  # Release the container binding before exporting one object; no list of copies.
  rm(get_object)
  if (exists('container', inherits=FALSE)) rm(container)
  if (exists('e', inherits=FALSE)) rm(e)
} else {
if(fmt=='rds'){if(nzchar(objname))f('object_name applies only to RData/rda inputs');x<-read_rds(); if(!ok(x))f(paste('Unsupported RDS class',cls(x))); nm<-''}else{e<-new.env(parent=baseenv());ns<-load_rdata(e);if(!length(ns))f('RData file is empty (no objects found)');desc<-paste(paste0(ns,' [',vapply(ns,function(k)cls(get(k,e)),''),']'),collapse='; ');if(nzchar(objname)){if(!objname%in%ns)f(paste0('Object ',sQuote(objname),' not found. Available objects: ',desc));nm<-objname;if(!ok(get(nm,e)))f(paste('Unsupported RData class',cls(get(nm,e)),'for object',sQuote(nm)))}else{candidates<-if(seurat_mode)ns[vapply(ns,function(k)inherits(get(k,e),'Seurat'),logical(1))]else ns;if(!length(candidates))f(paste('No Seurat object; Unsupported RData class. Available objects:',desc));if(length(candidates)>1)f(paste0('RData contains multiple objects; supply object_name. Available objects: ',desc));nm<-candidates[[1]];if(!ok(get(nm,e)))f(paste('Unsupported RData class',cls(get(nm,e)),'for object',sQuote(nm)))};x<-get(nm,e)}
}
manifest<-list(format=fmt,object_name=nm,class=cls(x),assay='',orientation='',obs=list(),var=list(),layers=list(),reductions=list(),warnings=character(),dropped=character())
matout<-function(m,file){if(is.null(rownames(m))||is.null(colnames(m))||anyNA(rownames(m))||anyNA(colnames(m))||any(!nzchar(rownames(m)))||any(!nzchar(colnames(m)))||anyDuplicated(rownames(m))||anyDuplicated(colnames(m)))f('Matrix axis IDs must be unique, nonempty and nonmissing');if(!(is.numeric(m)||inherits(m,'dMatrix')||inherits(m,'iMatrix')))f('Expression matrix must be numeric');if(!inherits(m,'sparseMatrix'))m<-Matrix(m,sparse=T);csc_out(m,file);list(rows=rownames(m),cols=colnames(m))}
# Binary CSC transfer (read by _read_csc in io/r_object_bridge.py): little-endian int32 header
# (nrow, ncol, nnz), int32 column pointers, int32 row indices, float64 values. Every sparse class
# (symmetric, triangular, diagonal, triplet, integer) is first expanded to a general dgCMatrix, so
# stored entries, explicit zeros and NA/NaN/Inf bit patterns are transferred exactly.
csc_out<-function(m,file){m<-as(as(as(m,'dMatrix'),'generalMatrix'),'CsparseMatrix');if(!is(m,'dgCMatrix'))f('Matrix could not be converted to dgCMatrix');con<-file(file,'wb');on.exit(close(con));writeBin(c(nrow(m),ncol(m),length(m@x)),con,size=4L,endian='little');writeBin(m@p,con,size=4L,endian='little');writeBin(m@i,con,size=4L,endian='little');writeBin(as.double(m@x),con,size=8L,endian='little');invisible(NULL)}
# Dense float64 transfer (read by _read_dense in io/r_object_bridge.py): little-endian int32 header
# (nrow, ncol), then the column-major values. Keeps every value including -0 and NA/NaN payloads.
dense_out<-function(m,file){m<-as.matrix(m);if(!is.numeric(m))f('Dense matrix must be numeric');storage.mode(m)<-'double';con<-file(file,'wb');on.exit(close(con));writeBin(c(nrow(m),ncol(m)),con,size=4L,endian='little');writeBin(as.vector(m),con,size=8L,endian='little');invisible(NULL)}
# Double columns also carry the 0-based positions of +Inf/-Inf (posinf/neginf): jsonlite writes
# infinities as null, which would otherwise read back as NaN.
# Atomic vectors, not as.list(): jsonlite serialises a list of length-1 elements ~100x slower,
# and the JSON differs only in the per-value [ ] wrapper that _one() in io/r_object_bridge.py removes.
metaout<-function(d,ids,prefix){if(is.null(d))return(list()); d<-as.data.frame(d,check.names=F); rn<-rownames(d);if(is.null(rn)||anyNA(rn)||any(!nzchar(rn))||anyDuplicated(rn)||!all(ids%in%rn))f(paste(prefix,'metadata IDs do not align'));d<-d[match(ids,rn),,drop=F];res<-list();for(i in seq_along(d)){v<-d[[i]];n<-names(d)[i];if(is.list(v)&&!is.factor(v))f(paste('Unsupported list metadata column',n));ty<-if(is.factor(v))'factor'else if(is.logical(v))'logical'else if(is.integer(v))'integer'else if(inherits(v,'Date')||inherits(v,'POSIXt'))'string'else if(is.numeric(v))'double'else if(is.character(v))'character'else f(paste('Unsupported metadata type',n));if(ty=='string'){manifest$warnings<<-c(manifest$warnings,paste('Converted temporal metadata to string:',prefix,n));manifest$dropped<<-c(manifest$dropped,paste('Temporal class/timezone:',prefix,n))};vals<-if(is.factor(v)||ty=='string')ifelse(is.na(v),NA_character_,as.character(v))else v;z<-list(name=n,type=ty,values=unname(vals));if(is.factor(v)){z$levels<-levels(v);z$ordered<-is.ordered(v)};if(ty=='double'){z$posinf<-which(v==Inf)-1L;z$neginf<-which(v==-Inf)-1L};res[[n]]<-z};res}
# Seurat objects always use the Seurat branch; generic mode is SCE or matrix only.
if (seurat_mode) {
  bridge_file <- sub('^--file=', '', grep('^--file=', commandArgs(), value=TRUE)[1])
  source(file.path(dirname(bridge_file), 'read_seurat_object.R'), local=TRUE)
}else if(inherits(x,'SingleCellExperiment')){an<-SummarizedExperiment::assayNames(x);if(nzchar(assayarg)){if(!assayarg%in%an)f('Unknown assay');main<-assayarg}else if(length(an)==1)main<-an else f('Multiple SCE assays require assay=');manifest$assay<-main; m<-SummarizedExperiment::assay(x,main);ids<-matout(m,file.path(out,'X.csc'));manifest$X<-list(file='X.csc',rows=ids$rows,cols=ids$cols,source=main,kind=if(main=='counts')'counts'else'unknown');for(l in an){q<-SummarizedExperiment::assay(x,l);if(identical(dimnames(q),dimnames(m))){fn<-paste0('layer_',length(manifest$layers)+1,'.csc');matout(q,file.path(out,fn));manifest$layers[[l]]<-list(file=fn,rows=ids$rows,cols=ids$cols,source=l,kind=if(l=='counts')'counts'else'unknown')}else{manifest$warnings<-c(manifest$warnings,paste('Skipped non-aligned layer',l));manifest$dropped<-c(manifest$dropped,paste('layer',l))}};manifest$obs<-metaout(as.data.frame(SummarizedExperiment::colData(x)),ids$cols,'obs');manifest$var<-metaout(as.data.frame(SummarizedExperiment::rowData(x)),ids$rows,'var');rd<-SingleCellExperiment::reducedDims(x);for(r in names(rd)){v<-rd[[r]];if(all(ids$cols%in%rownames(v))){v<-v[ids$cols,,drop=F];fn<-paste0('red_',length(manifest$reductions)+1,'.csc');csc_out(Matrix(t(v),sparse=T),file.path(out,fn));manifest$reductions[[r]]<-list(file=fn,rows=colnames(v),cols=rownames(v))}};if(length(SingleCellExperiment::altExpNames(x)))manifest$dropped<-c(manifest$dropped,'altExps')
}else{if(!nzchar(orient)||!orient%in%c('features_by_cells','cells_by_features'))f('Matrix requires orientation=features_by_cells or cells_by_features');if(is.null(dimnames(x)[[1]])||is.null(dimnames(x)[[2]]))f('Matrix requires dimnames');m<-if(orient=='features_by_cells')x else t(x);ids<-matout(m,file.path(out,'X.csc'));manifest$X<-list(file='X.csc',rows=ids$rows,cols=ids$cols,source='X',kind=if(objname=='')'unknown'else'unknown');manifest$orientation<-orient}
# digits=I(17): jsonlite's digits=NA keeps only 15 significant digits, which rounds doubles;
# 17 significant digits round-trip every IEEE double exactly through Python's json.
jsonlite::write_json(manifest,file.path(out,'manifest.json'),auto_unbox=FALSE,null='null',na='null',dataframe='rows',digits=I(17))
