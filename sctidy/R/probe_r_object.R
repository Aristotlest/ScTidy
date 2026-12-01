# Report object classes and package availability before any conversion.
# Base R only, so missing packages are reported instead of failing here.
# Output: tab-separated lines "package<TAB>name<TAB>TRUE|FALSE" and
# "object<TAB>name<TAB>class1/class2".
a <- commandArgs(TRUE); inp <- a[1]; fmt <- a[2]
emit <- function(...) cat(paste(..., sep='\t'), '\n', sep='')
for (pkg in c('Matrix', 'jsonlite', 'SeuratObject', 'SingleCellExperiment', 'SummarizedExperiment'))
  emit('package', pkg, requireNamespace(pkg, quietly=TRUE))
cls <- function(x) {
  k <- class(x)
  # matrix-like base objects report 'matrix'; sparse Matrix classes inherit 'Matrix'
  if (is.matrix(x)) k <- unique(c(k, 'matrix'))
  if (isS4(x) && methods::is(x, 'Matrix')) k <- unique(c(k, 'Matrix'))
  if (isS4(x) && methods::is(x, 'SingleCellExperiment')) k <- unique(c(k, 'SingleCellExperiment'))
  paste(k, collapse='/')
}
if (fmt == 'rds') {
  x <- suppressWarnings(readRDS(inp))
  emit('object', '', cls(x))
} else {
  e <- new.env(parent=baseenv())
  for (k in suppressWarnings(load(inp, envir=e))) emit('object', k, cls(get(k, e, inherits=FALSE)))
}
