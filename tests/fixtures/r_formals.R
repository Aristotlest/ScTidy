# Emit JSON {function: [{name, default, literal}]} for top-level R functions in r_scripts
# without executing script bodies (only function expressions are evaluated).
args <- commandArgs(TRUE); root <- args[1]; out_file <- args[2]
lit <- function(x) {
  if (is.null(x)) return(list(literal = TRUE, value = NULL))
  if (is.symbol(x) && identical(as.character(x), "")) return(list(literal = TRUE, missing = TRUE))
  v <- tryCatch(eval(x, baseenv()), error = function(e) e)
  if (inherits(v, "error") || is.function(v) || !(is.atomic(v) || is.null(v)))
    return(list(literal = FALSE, text = paste(deparse(x), collapse = " ")))
  if (is.null(v)) return(list(literal = TRUE, value = NULL))
  list(literal = TRUE, value = if (is.numeric(v)) sprintf("%.17g", v) else v,
       type = typeof(v), length = length(v), na = is.na(v))
}
res <- list()
for (f in list.files(root, pattern = "\\.R$", full.names = TRUE)) {
  ex <- parse(f, keep.source = FALSE)
  for (e in ex) {
    if (!is.call(e) || !as.character(e[[1]]) %in% c("<-", "=")) next
    lhs <- e[[2]]; rhs <- e[[3]]
    if (!is.symbol(lhs)) next
    name <- as.character(lhs)
    fun <- NULL
    if (is.call(rhs) && identical(rhs[[1]], as.name("function"))) fun <- eval(rhs, new.env(parent = baseenv()))
    else if (is.call(rhs) && identical(rhs[[1]], as.name("local"))) {
      fun <- tryCatch(eval(rhs, new.env(parent = globalenv())), error = function(e) NULL)
      if (!is.function(fun)) fun <- NULL
    }
    if (is.null(fun) || startsWith(name, ".")) next
    fm <- formals(fun)
    res[[name]] <- list(file = basename(f),
                        formals = lapply(names(fm), function(n) c(list(name = n), lit(fm[[n]]))))
  }
}
jsonlite::write_json(res, out_file, auto_unbox = TRUE, null = "null", digits = NA)
