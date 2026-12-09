# Report object classes and package availability before any conversion.
# Base R only, so missing packages are reported instead of failing here.
# Output: tab-separated lines "package<TAB>name<TAB>TRUE|FALSE" and
# "object<TAB>name<TAB>class1/class2".
#
# Session mode (third argument 'session'): the input is loaded once, the probe lines are
# followed by "ready", and the process then serves export requests from stdin, one JSON
# array per line holding the read_r_object.R arguments. Each request runs read_r_object.R
# on the already loaded objects and answers "done" or "error<TAB><JSON message>"; "quit"
# or end of input ends the session. This avoids deserialising the file a second time.
a <- commandArgs(TRUE); inp <- a[1]; fmt <- a[2]
session <- length(a) >= 3L && identical(a[3], 'session')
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
  preloaded <- list(x=x, e=NULL, names=character())
  rm(x)
} else {
  e <- new.env(parent=baseenv())
  loaded <- suppressWarnings(load(inp, envir=e))
  for (k in loaded) emit('object', k, cls(get(k, e, inherits=FALSE)))
  preloaded <- list(x=NULL, e=e, names=loaded)
  rm(e, loaded)
}
if (session) {
  bridge_dir <- dirname(sub('^--file=', '', grep('^--file=', commandArgs(), value=TRUE)[1]))
  emit('ready'); flush(stdout())
  con <- file('stdin'); open(con)
  repeat {
    line <- readLines(con, n=1L)
    if (!length(line) || identical(line, 'quit')) break
    run <- new.env(parent=globalenv())
    run$a <- as.character(jsonlite::fromJSON(line))
    run$preloaded <- preloaded
    msg <- tryCatch({ source(file.path(bridge_dir, 'read_r_object.R'), local=run); '' },
                    error=function(err) conditionMessage(err))
    rm(run)
    if (nzchar(msg)) emit('error', jsonlite::toJSON(msg, auto_unbox=TRUE)) else emit('done')
    flush(stdout())
  }
}
