# Seurat-only IO branch; shared typed metadata and sparse writer live in read_r_object.R.
opts <- jsonlite::fromJSON(a[7])
assays <- SeuratObject::Assays(x)
an <- if (nzchar(assayarg)) assayarg else SeuratObject::DefaultAssay(x)
if (!an %in% assays) f(paste('Unknown assay:', an))
obj <- x[[an]]
if (!inherits(obj, 'Assay') && !inherits(obj, 'Assay5')) f('Unsupported Seurat assay class')
manifest$assay <- an
manifest$default_assay <- SeuratObject::DefaultAssay(x)
manifest$available_assays <- assays
manifest$unconverted_assays <- setdiff(assays, an)
is5 <- inherits(obj, 'Assay5')
available <- if (is5) SeuratObject::Layers(obj, search=NA) else c('counts', 'data', 'scale.data')
check_ids <- function(ids, label) {
  if (is.null(ids) || anyNA(ids) || any(!nzchar(trimws(ids))) || anyDuplicated(ids))
    f(paste(label, 'axis IDs must be unique, nonempty and nonmissing'))
}
if (anyDuplicated(available)) f('Ambiguous duplicate layer names')
get_layer <- function(name, role) {
  if (!name %in% available)
    f(paste('Missing', role, 'layer:', name, '(counts are mandatory)'))
  # LayerData uses regex matching; anchor and escape the exact source name.
  chars <- strsplit(name, '', fixed=TRUE)[[1]]
  slash <- intToUtf8(92L)
  special <- c('.', '+', '*', '?', '^', '$', '(', ')', '[', ']', '{', '}', '|', slash)
  exact <- paste0('^', paste0(ifelse(chars %in% special, paste0(slash, chars), chars), collapse=''), '$')
  m <- if (is5) SeuratObject::LayerData(obj, layer=exact, fast=FALSE) else methods::slot(obj, name)
  if (length(dim(m)) != 2L || !nrow(m) || !ncol(m)) f(paste('Missing/empty', role, 'layer:', name))
  check_ids(rownames(m), paste('Layer', name, 'feature'))
  check_ids(colnames(m), paste('Layer', name, 'cell'))
  m
}
# Keep object cell order; split layers additionally follow assay feature order.
cells <- colnames(x)
check_ids(cells, 'Object cell')
check_ids(rownames(obj), 'Assay feature')
check_ids(colnames(obj), 'Assay cell')
counts_sources <- opts$counts
joined <- is5 && identical(opts$counts, 'counts') && !'counts' %in% available &&
          any(startsWith(available, 'counts.'))
if (joined) {
  counts_sources <- available[startsWith(available, 'counts.')]
  parts <- lapply(counts_sources, function(n) get_layer(n, 'counts'))
  policy <- opts$feature_policy
  if (is.null(policy)) policy <- 'strict'
  if (!policy %in% c('strict', 'union')) f('feature_policy must be strict or union')
  assay_features <- rownames(obj)
  if (!setequal(unique(unlist(lapply(parts, rownames), use.names=FALSE)), assay_features))
    f('Split counts feature union differs from assay; cannot drop assay features')
  coverage <- list()
  for (i in seq_along(parts)) {
    m <- parts[[i]]
    missing_features <- setdiff(assay_features, rownames(m))
    if (policy == 'strict' && length(missing_features))
      f(paste('Split counts feature axis differs from assay:', counts_sources[i],
              '(same feature set required; no zero filling; explicitly select feature_policy=union)'))
    coverage[[counts_sources[i]]] <- list(source=counts_sources[i],
      n_features=nrow(m), n_cells=ncol(m), feature_ids=unname(as.list(rownames(m))),
      cell_ids=unname(as.list(colnames(m))), missing_feature_ids=unname(as.list(missing_features)),
      n_missing_features=length(missing_features))
    if (!inherits(m, 'sparseMatrix')) m <- Matrix::Matrix(m, sparse=TRUE)
    # Remap stored entries only; absent rows remain structural zeros, never dense masks.
    entries <- summary(as(m, 'dgCMatrix'))
    parts[[i]] <- Matrix::sparseMatrix(i=match(rownames(m), assay_features)[entries$i],
      j=entries$j, x=entries$x, dims=c(length(assay_features), ncol(m)),
      dimnames=list(assay_features, colnames(m)))
  }
  manifest$counts_feature_coverage <- coverage
  if (policy == 'union' && any(vapply(coverage, function(z) z$n_missing_features > 0L, logical(1)))) {
    context <- paste0('file ', shQuote(inp), if (nzchar(nm)) paste0(', object ', shQuote(nm)) else '',
                      ', assay ', shQuote(an))
    manifest$warnings <- c(manifest$warnings, paste0('feature_policy=union in ', context,
      ': split counts aligned by feature union; absent layer features filled with zero for a ',
      'Seurat-compatible representation. This policy assumption does not establish missing measurements as known zeros; ',
      'see counts_feature_coverage for source-layer feature/cell coverage and missing feature IDs.'))
  }
  combined_cells <- unlist(lapply(parts, colnames), use.names=FALSE)
  if (anyDuplicated(combined_cells)) f('Split counts cell axes overlap; cells must be mutually exclusive')
  if (!setequal(combined_cells, cells)) f('Split counts layers do not cover all Seurat cells exactly')
  counts <- do.call(cbind, parts)
} else {
  counts <- get_layer(opts$counts, 'counts')
}
if (!setequal(colnames(counts), cells))
  f('Selected counts layer does not cover all Seurat cells; subset the object explicitly in Seurat first')
counts <- counts[, match(cells, colnames(counts)), drop=FALSE]
features <- rownames(counts)
if (!setequal(features, rownames(obj)))
  f('Selected counts feature axis differs from assay; subset the assay explicitly in Seurat first')
manifest$feature_policy <- if (is.null(opts$feature_policy)) 'strict' else opts$feature_policy
manifest$missing_feature_semantics <- if (joined && identical(manifest$feature_policy, 'union'))
  'Absent layer features are zero-filled by explicit representation policy, not known measured zeros' else
  'No missing-feature zero filling'
manifest$counts_sources <- counts_sources
manifest$counts_joined <- joined
manifest$counts_axis_order <- list(features=if (joined) 'assay' else 'selected_counts', cells='object')
matrices <- list(counts=counts)
for (role in c('data', 'scale')) {
  name <- opts[[role]]
  if (!is.null(name)) {
    m <- get_layer(name, role)
    if (!setequal(rownames(m), features) || !setequal(colnames(m), cells))
      f(paste('Selected', role, 'has different feature/cell axes; cannot map to AnnData layer without loss'))
    matrices[[role]] <- m[match(features, rownames(m)), match(cells, colnames(m)), drop=FALSE]
  }
}
# X and counts layer are independent copies on the Python side, per object construction contract.
for (role in names(matrices)) {
  filename <- paste0(role, '.mtx')
  ids <- matout(matrices[[role]], file.path(out, filename))
  manifest$layers[[role]] <- list(file=filename, rows=ids$rows, cols=ids$cols,
                                  source=if(role=='counts') counts_sources else opts[[role]], kind=if(role=='counts') 'counts' else 'unknown')
}
manifest$X <- manifest$layers[[opts$x]]
manifest$obs <- metaout(x@meta.data, cells, 'obs')
vmeta <- if (is5) obj@meta.data else obj@meta.features
# Assay5 metadata rows are positional in its feature map, not necessarily named.
if (is5) {
  if (nrow(vmeta) != nrow(obj)) f('Assay5 feature metadata dimension mismatch')
  rownames(vmeta) <- rownames(obj)
}
manifest$var <- metaout(vmeta, features, 'var')
ident <- SeuratObject::Idents(x)
col <- 'active_ident'
while (col %in% names(manifest$obs)) col <- paste0(col, '_')
manifest$obs[[col]] <- list(name=col, type='factor', values=unname(as.list(as.character(ident[cells]))),
                           levels=levels(ident), ordered=is.ordered(ident))
manifest$active_ident <- col
if (isTRUE(opts$reductions)) {
  for (r in SeuratObject::Reductions(x)) {
    v <- SeuratObject::Embeddings(x[[r]])
    if (is.null(rownames(v)) || anyNA(rownames(v)) || any(!nzchar(trimws(rownames(v)))) ||
        anyDuplicated(rownames(v)) || !all(cells %in% rownames(v)))
      f(paste('Reduction barcodes do not align:', r))
    v <- v[match(cells, rownames(v)), , drop=FALSE]
    filename <- paste0('red_', length(manifest$reductions)+1L, '.mtx')
    z <- matout(Matrix::Matrix(t(v), sparse=TRUE), file.path(out, filename))
    manifest$reductions[[r]] <- list(file=filename, rows=z$rows, cols=z$cols)
  }
  # Only the exact Seurat reduction name 'umap' maps to standard obsm['X_umap'].
  # Preserve custom/case-variant names verbatim; never infer a method from dimensions.
  if (!'umap' %in% SeuratObject::Reductions(x)) {
    context <- paste0('file ', shQuote(inp), if (nzchar(nm)) paste0(', object ', shQuote(nm)) else '')
    manifest$warnings <- c(manifest$warnings, paste0(
      'No UMAP reduction (exact Seurat name ', shQuote('umap'), ') in ', context,
      '; existing embeddings are retained; UMAP was not computed.'))
  }
}
selected <- c(counts_sources, unlist(opts[c('data', 'scale')], use.names=FALSE))
manifest$unconverted_layers <- setdiff(available, selected)
manifest$dropped <- c(
  paste('Unconverted assays:', paste(setdiff(assays, an), collapse=', ')),
  paste('Unconverted layers:', paste(setdiff(available, selected), collapse=', ')),
  'graphs, spatial/images, misc, tools, commands, feature loadings and other Seurat-specific state are not converted')
if (!isTRUE(opts$reductions) && length(SeuratObject::Reductions(x)))
  manifest$dropped <- c(manifest$dropped, 'reductions (opt in with reductions=True)')
