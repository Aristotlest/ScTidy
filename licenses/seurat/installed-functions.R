# Installed Seurat 5.4.0: FastRowScale
function (mat, center = TRUE, scale = TRUE, scale_max = 10) 
{
    if (center) {
        rm <- rowMeans2(x = mat, na.rm = TRUE)
    }
    if (scale) {
        if (center) {
            rsd <- rowSds(mat, center = rm)
        }
        else {
            rsd <- sqrt(x = rowSums2(x = mat^2)/(ncol(x = mat) - 
                1))
        }
    }
    if (center) {
        mat <- mat - rm
    }
    if (scale) {
        mat <- mat/rsd
    }
    if (scale_max != Inf) {
        mat[mat > scale_max] <- scale_max
    }
    return(mat)
}

# Installed Seurat 5.4.0: FastSparseRowScale
function (mat, scale = TRUE, center = TRUE, scale_max = 10, display_progress = TRUE) 
{
    .Call("_Seurat_FastSparseRowScale", PACKAGE = "Seurat", mat, 
        scale, center, scale_max, display_progress)
}

# Installed Seurat 5.4.0: FastSparseRowScaleWithKnownStats
function (mat, mu, sigma, scale = TRUE, center = TRUE, scale_max = 10, 
    display_progress = TRUE) 
{
    .Call("_Seurat_FastSparseRowScaleWithKnownStats", PACKAGE = "Seurat", 
        mat, mu, sigma, scale, center, scale_max, display_progress)
}

# Installed Seurat 5.4.0: FilterAnchors
function (object, assay = NULL, slot = "data", integration.name = "integrated", 
    features = NULL, k.filter = 200, nn.method = "annoy", n.trees = 50, 
    eps = 0, verbose = TRUE) 
{
    if (verbose) {
        message("Filtering anchors")
    }
    assay <- assay %||% DefaultAssay(object = object)
    features <- features %||% VariableFeatures(object = object)
    if (length(x = features) == 0) {
        stop("No features provided and no VariableFeatures computed.")
    }
    features <- unique(x = features)
    neighbors <- GetIntegrationData(object = object, integration.name = integration.name, 
        slot = "neighbors")
    nn.cells1 <- neighbors$cells1
    nn.cells2 <- neighbors$cells2
    if (min(length(x = nn.cells1), length(x = nn.cells2)) < k.filter) {
        warning("Number of anchor cells is less than k.filter. Retaining all anchors.")
        k.filter <- min(length(x = nn.cells1), length(x = nn.cells2))
        anchors <- GetIntegrationData(object = object, integration.name = integration.name, 
            slot = "anchors")
    }
    else {
        cn.data1 <- L2Norm(mat = as.matrix(x = t(x = GetAssayData(object = object[[assay[1]]], 
            layer = slot)[features, nn.cells1])), MARGIN = 1)
        cn.data2 <- L2Norm(mat = as.matrix(x = t(x = GetAssayData(object = object[[assay[2]]], 
            layer = slot)[features, nn.cells2])), MARGIN = 1)
        nn <- NNHelper(data = cn.data2[nn.cells2, ], query = cn.data1[nn.cells1, 
            ], k = k.filter, method = nn.method, n.trees = n.trees, 
            eps = eps)
        anchors <- GetIntegrationData(object = object, integration.name = integration.name, 
            slot = "anchors")
        position <- sapply(X = 1:nrow(x = anchors), FUN = function(x) {
            which(x = anchors[x, "cell2"] == Indices(object = nn)[anchors[x, 
                "cell1"], ])[1]
        })
        anchors <- anchors[!is.na(x = position), ]
        if (verbose) {
            message("\tRetained ", nrow(x = anchors), " anchors")
        }
    }
    object <- SetIntegrationData(object = object, integration.name = integration.name, 
        slot = "anchors", new.data = anchors)
    return(object)
}

# Installed Seurat 5.4.0: FindAnchorPairs
function (object, integration.name = "integrated", k.anchor = 5, 
    verbose = TRUE) 
{
    neighbors <- GetIntegrationData(object = object, integration.name = integration.name, 
        slot = "neighbors")
    max.nn <- c(ncol(x = neighbors$nnab), ncol(x = neighbors$nnba))
    if (any(k.anchor > max.nn)) {
        message(paste0("warning: requested k.anchor = ", k.anchor, 
            ", only ", min(max.nn), " in dataset"))
        k.anchor <- min(max.nn)
    }
    if (verbose) {
        message("Finding anchors")
    }
    nn.cells1 <- neighbors$cells1
    nn.cells2 <- neighbors$cells2
    cell1.index <- suppressWarnings(which(colnames(x = object) == 
        nn.cells1, arr.ind = TRUE))
    ncell <- 1:nrow(x = neighbors$nnab)
    ncell <- ncell[ncell %in% cell1.index]
    anchors <- list()
    anchors$cell1 <- rep(x = 0, length(x = ncell) * 5)
    anchors$cell2 <- anchors$cell1
    anchors$score <- anchors$cell1 + 1
    idx <- 0
    indices.ab <- Indices(object = neighbors$nnab)
    indices.ba <- Indices(object = neighbors$nnba)
    for (cell in ncell) {
        neighbors.ab <- indices.ab[cell, 1:k.anchor]
        mutual.neighbors <- which(x = indices.ba[neighbors.ab, 
            1:k.anchor, drop = FALSE] == cell, arr.ind = TRUE)[, 
            1]
        for (i in neighbors.ab[mutual.neighbors]) {
            idx <- idx + 1
            anchors$cell1[idx] <- cell
            anchors$cell2[idx] <- i
            anchors$score[idx] <- 1
        }
    }
    anchors$cell1 <- anchors$cell1[1:idx]
    anchors$cell2 <- anchors$cell2[1:idx]
    anchors$score <- anchors$score[1:idx]
    anchors <- t(x = do.call(what = rbind, args = anchors))
    anchors <- as.matrix(x = anchors)
    object <- SetIntegrationData(object = object, integration.name = integration.name, 
        slot = "anchors", new.data = anchors)
    if (verbose) {
        message(paste0("\tFound ", nrow(x = anchors), " anchors"))
    }
    return(object)
}

# Installed Seurat 5.4.0: FindAnchors
function (object.pair, assay, slot, cells1, cells2, internal.neighbors, 
    reduction, reduction.2 = character(), nn.reduction = reduction, 
    dims = 1:10, k.anchor = 5, k.filter = 200, k.score = 30, 
    max.features = 200, nn.method = "annoy", n.trees = 50, nn.idx1 = NULL, 
    nn.idx2 = NULL, eps = 0, projected = FALSE, verbose = TRUE) 
{
    if (inherits(x = object.pair[[assay[1]]], what = "Assay")) {
        FindAnchors.function <- FindAnchors_v3
    }
    else if (inherits(x = object.pair[[assay[1]]], what = "Assay5")) {
        FindAnchors.function <- FindAnchors_v5
    }
    anchors <- FindAnchors.function(object.pair = object.pair, 
        assay = assay, slot = slot, cells1 = cells1, cells2 = cells2, 
        internal.neighbors = internal.neighbors, reduction = reduction, 
        reduction.2 = reduction.2, nn.reduction = nn.reduction, 
        dims = dims, k.anchor = k.anchor, k.filter = k.filter, 
        k.score = k.score, max.features = max.features, nn.method = nn.method, 
        n.trees = n.trees, nn.idx1 = nn.idx1, nn.idx2 = nn.idx2, 
        eps = eps, projected = projected, verbose = verbose)
    return(anchors)
}

# Installed Seurat 5.4.0: FindAnchors_v3
function (object.pair, assay, slot, cells1, cells2, internal.neighbors, 
    reduction, reduction.2 = character(), nn.reduction = reduction, 
    dims = 1:10, k.anchor = 5, k.filter = 200, k.score = 30, 
    max.features = 200, nn.method = "annoy", n.trees = 50, nn.idx1 = NULL, 
    nn.idx2 = NULL, eps = 0, projected = FALSE, verbose = TRUE) 
{
    k.neighbor <- k.anchor
    if (!is.na(x = k.score)) {
        k.neighbor <- max(k.anchor, k.score)
    }
    object.pair <- FindNN(object = object.pair, cells1 = cells1, 
        cells2 = cells2, internal.neighbors = internal.neighbors, 
        dims = dims, reduction = reduction, reduction.2 = reduction.2, 
        nn.reduction = nn.reduction, k = k.neighbor, nn.method = nn.method, 
        n.trees = n.trees, nn.idx1 = nn.idx1, nn.idx2 = nn.idx2, 
        eps = eps, verbose = verbose)
    object.pair <- FindAnchorPairs(object = object.pair, integration.name = "integrated", 
        k.anchor = k.anchor, verbose = verbose)
    if (!is.na(x = k.filter)) {
        top.features <- TopDimFeatures(object = object.pair, 
            reduction = reduction, dims = dims, features.per.dim = 100, 
            max.features = max.features, projected = projected)
        if (length(top.features) == 2) {
            top.features <- intersect(top.features[[1]], top.features[[2]])
        }
        else {
            top.features <- as.vector(top.features)
        }
        top.features <- top.features[top.features %in% rownames(x = object.pair)]
        object.pair <- FilterAnchors(object = object.pair, assay = assay, 
            slot = slot, integration.name = "integrated", features = top.features, 
            k.filter = k.filter, nn.method = nn.method, n.trees = n.trees, 
            eps = eps, verbose = verbose)
    }
    if (!is.na(x = k.score)) {
        object.pair = ScoreAnchors(object = object.pair, assay = DefaultAssay(object = object.pair), 
            integration.name = "integrated", verbose = verbose, 
            k.score = k.score)
    }
    anchors <- GetIntegrationData(object = object.pair, integration.name = "integrated", 
        slot = "anchors")
    return(anchors)
}

# Installed Seurat 5.4.0: FindNN
function (object, cells1 = NULL, cells2 = NULL, internal.neighbors, 
    grouping.var = NULL, dims = 1:10, reduction = "cca.l2", reduction.2 = character(), 
    nn.dims = dims, nn.reduction = reduction, k = 300, nn.method = "annoy", 
    n.trees = 50, nn.idx1 = NULL, nn.idx2 = NULL, eps = 0, integration.name = "integrated", 
    verbose = TRUE) 
{
    if (xor(x = is.null(x = cells1), y = is.null(x = cells2))) {
        stop("cells1 and cells2 must both be specified")
    }
    if (!is.null(x = cells1) && !is.null(x = cells2) && !is.null(x = grouping.var)) {
        stop("Specify EITHER grouping.var or cells1/2.")
    }
    if (is.null(x = cells1) && is.null(x = cells2) && is.null(x = grouping.var)) {
        stop("Please set either cells1/2 or grouping.var")
    }
    if (!is.null(x = grouping.var)) {
        if (nrow(x = unique(x = object[[grouping.var]])) != 2) {
            stop("Number of groups in grouping.var not equal to 2.")
        }
        groups <- names(x = sort(x = table(object[[grouping.var]]), 
            decreasing = TRUE))
        cells1 <- colnames(x = object)[object[[grouping.var]] == 
            groups[[1]]]
        cells2 <- colnames(x = object)[object[[grouping.var]] == 
            groups[[2]]]
    }
    if (verbose) {
        message("Finding neighborhoods")
    }
    dim.data.self <- Embeddings(object = object[[nn.reduction]])[, 
        nn.dims]
    if (!is.null(x = internal.neighbors[[1]])) {
        nnaa <- internal.neighbors[[1]]
    }
    else {
        dims.cells1.self <- dim.data.self[cells1, ]
        nnaa <- NNHelper(data = dims.cells1.self, k = k + 1, 
            method = nn.method, n.trees = n.trees, eps = eps, 
            cache.index = TRUE, index = nn.idx1)
        nn.idx1 <- Index(object = nnaa)
    }
    if (!is.null(x = internal.neighbors[[2]])) {
        nnbb <- internal.neighbors[[2]]
    }
    else {
        dims.cells2.self <- dim.data.self[cells2, ]
        nnbb <- NNHelper(data = dims.cells2.self, k = k + 1, 
            method = nn.method, n.trees = n.trees, eps = eps, 
            cache.index = TRUE)
        nn.idx2 <- Index(object = nnbb)
    }
    if (length(x = reduction.2) > 0) {
        nnab <- NNHelper(data = Embeddings(object = object[[reduction.2]])[cells2, 
            nn.dims], query = Embeddings(object = object[[reduction.2]])[cells1, 
            nn.dims], k = k, method = nn.method, n.trees = n.trees, 
            eps = eps, index = if (reduction.2 == nn.reduction) 
                nn.idx2
            else NULL)
        nnba <- NNHelper(data = Embeddings(object = object[[reduction]])[cells1, 
            nn.dims], query = Embeddings(object = object[[reduction]])[cells2, 
            nn.dims], k = k, method = nn.method, n.trees = n.trees, 
            eps = eps, index = if (reduction == nn.reduction) 
                nn.idx1
            else NULL)
    }
    else {
        dim.data.opposite <- Embeddings(object = object[[reduction]])[, 
            dims]
        dims.cells1.opposite <- dim.data.opposite[cells1, ]
        dims.cells2.opposite <- dim.data.opposite[cells2, ]
        nnab <- NNHelper(data = dims.cells2.opposite, query = dims.cells1.opposite, 
            k = k, method = nn.method, n.trees = n.trees, eps = eps, 
            index = if (reduction == nn.reduction) 
                nn.idx2
            else NULL)
        nnba <- NNHelper(data = dims.cells1.opposite, query = dims.cells2.opposite, 
            k = k, method = nn.method, n.trees = n.trees, eps = eps, 
            index = if (reduction == nn.reduction) 
                nn.idx1
            else NULL)
    }
    object <- SetIntegrationData(object = object, integration.name = integration.name, 
        slot = "neighbors", new.data = list(nnaa = nnaa, nnab = nnab, 
            nnba = nnba, nnbb = nnbb, cells1 = cells1, cells2 = cells2))
    return(object)
}

# Installed Seurat 5.4.0: FindTransferAnchors
function (reference, query, normalization.method = "LogNormalize", 
    recompute.residuals = TRUE, reference.assay = NULL, reference.neighbors = NULL, 
    query.assay = NULL, reduction = "pcaproject", reference.reduction = NULL, 
    project.query = FALSE, features = NULL, scale = TRUE, npcs = 30, 
    l2.norm = TRUE, dims = 1:30, k.anchor = 5, k.filter = NA, 
    k.score = 30, max.features = 200, nn.method = "annoy", n.trees = 50, 
    eps = 0, approx.pca = TRUE, mapping.score.k = NULL, verbose = TRUE) 
{
    op <- options(Seurat.object.assay.calcn = FALSE)
    on.exit(expr = options(op), add = TRUE)
    ValidateParams_FindTransferAnchors(reference = reference, 
        query = query, normalization.method = normalization.method, 
        recompute.residuals = recompute.residuals, reference.assay = reference.assay, 
        reference.neighbors = reference.neighbors, query.assay = query.assay, 
        reduction = reduction, reference.reduction = reference.reduction, 
        project.query = project.query, features = features, scale = scale, 
        npcs = npcs, l2.norm = l2.norm, dims = dims, k.anchor = k.anchor, 
        k.filter = k.filter, k.score = k.score, max.features = max.features, 
        nn.method = nn.method, n.trees = n.trees, eps = eps, 
        approx.pca = approx.pca, mapping.score.k = mapping.score.k, 
        verbose = verbose)
    projected <- ifelse(test = reduction == "pcaproject", yes = TRUE, 
        no = FALSE)
    reduction.2 <- character()
    feature.mean <- NULL
    reference.reduction.init <- reference.reduction
    if (inherits(x = reference[[reference.assay]], what = "Assay5")) {
        if (length(Layers(reference, search = "data")) > 1) {
            reference[[reference.assay]] <- JoinLayers(reference[[reference.assay]], 
                layers = "data", new = "data")
        }
    }
    if (normalization.method == "SCT") {
        if (is.null(x = reference.reduction)) {
            reference <- suppressWarnings(expr = GetResidual(object = reference, 
                assay = reference.assay, features = features, 
                verbose = FALSE))
            features <- intersect(x = features, y = rownames(reference[[reference.assay]]$scale.data))
            VariableFeatures(reference) <- features
        }
        if (IsSCT(assay = query[[query.assay]])) {
            query <- suppressWarnings(expr = GetResidual(object = query, 
                assay = query.assay, features = features, verbose = FALSE))
        }
    }
    if (query.assay != reference.assay) {
        suppressWarnings(expr = query <- RenameAssays(object = query, 
            assay.name = query.assay, new.assay.name = reference.assay, 
            verbose = FALSE))
        DefaultAssay(query) <- reference.assay
    }
    suppressWarnings(query <- DietSeurat(object = query, assays = reference.assay, 
        dimreducs = reference.reduction, features = features, 
        scale.data = TRUE))
    if (!is.null(reference.reduction) && slot(object = reference[[reference.reduction]], 
        name = "assay.used") != reference.assay) {
        warnings("reference assay is diffrent from the assay.used in", 
            reference.reduction)
        slot(object = reference[[reference.reduction]], name = "assay.used") <- reference.assay
    }
    suppressWarnings(reference <- DietSeurat(object = reference, 
        assays = reference.assay, dimreducs = reference.reduction, 
        features = features, scale.data = TRUE))
    query <- RenameCells(object = query, new.names = paste0(Cells(x = query), 
        "_", "query"))
    reference <- RenameCells(object = reference, new.names = paste0(Cells(x = reference), 
        "_", "reference"))
    if (normalization.method == "SCT") {
        model_list <- reference[[reference.assay]]@SCTModel.list
        if (length(x = model_list) > 1) {
            model_cell_counts <- sapply(X = model_list, FUN = function(model) {
                length(x = Cells(x = model))
            })
            best_model_index <- which.max(model_cell_counts)
            chosen_model <- model_list[[best_model_index]]
            reference[["SCT"]] <- CreateSCTAssayObject(data = GetAssayData(object = reference[["SCT"]], 
                layer = "data"), scale.data = GetAssayData(object = reference[["SCT"]], 
                layer = "scale.data"), SCTModel.list = chosen_model)
            message("Selected the SCT model fitted on the most cells.")
        }
        else {
            message("Only one SCT model detected; no need to select.")
        }
    }
    if (reduction == "pcaproject") {
        if (project.query) {
            if (is.null(x = reference.reduction)) {
                reference.reduction <- "pca"
                if (verbose) {
                  message("Performing PCA on the provided query using ", 
                    length(x = features), " features as input.")
                }
                if (normalization.method == "LogNormalize") {
                  query <- ScaleData(object = query, features = features, 
                    do.scale = scale, verbose = FALSE)
                }
                query <- RunPCA(object = query, npcs = npcs, 
                  reduction.name = reference.reduction, verbose = FALSE, 
                  features = features, approx = approx.pca)
            }
            projected.pca <- ProjectCellEmbeddings(reference = query, 
                reduction = reference.reduction, query = reference, 
                scale = scale, dims = dims, feature.mean = feature.mean, 
                verbose = verbose, normalization.method = normalization.method)
            orig.embeddings <- Embeddings(object = query[[reference.reduction]])[, 
                dims]
            orig.loadings <- Loadings(object = query[[reference.reduction]])
        }
        else {
            if (is.null(x = reference.reduction)) {
                reference.reduction <- "pca"
                if (verbose) {
                  message("Performing PCA on the provided reference using ", 
                    length(x = features), " features as input.")
                }
                if (normalization.method == "LogNormalize") {
                  reference <- ScaleData(object = reference, 
                    features = features, do.scale = scale, verbose = FALSE)
                }
                reference <- RunPCA(object = reference, npcs = npcs, 
                  verbose = FALSE, features = features, approx = approx.pca)
            }
            if (paste0("nCount_", query.assay) %in% colnames(query[[]])) {
                query_nCount_UMI <- query[[]][, paste0("nCount_", 
                  query.assay)]
                names(x = query_nCount_UMI) <- colnames(x = query)
            }
            else {
                query_nCount_UMI <- NULL
            }
            projected.pca <- ProjectCellEmbeddings(reference = reference, 
                reduction = reference.reduction, normalization.method = normalization.method, 
                query = query, scale = scale, dims = dims, nCount_UMI = query_nCount_UMI, 
                feature.mean = feature.mean, verbose = verbose)
            orig.embeddings <- Embeddings(object = reference[[reference.reduction]])[, 
                dims]
            orig.loadings <- Loadings(object = reference[[reference.reduction]])
        }
        combined.pca <- CreateDimReducObject(embeddings = as.matrix(x = rbind(orig.embeddings, 
            projected.pca)), key = "ProjectPC_", assay = reference.assay)
        ref.diet <- DietSeurat(object = reference, counts = FALSE)
        query.diet <- DietSeurat(object = query, counts = FALSE)
        counts.list <- list(reference = LayerData(ref.diet[[reference.assay]], 
            layer = "data"))
        query.data.list <- list()
        for (i in Layers(object = query.diet[[reference.assay]], 
            search = "data")) {
            data.layer.name <- gsub(pattern = "data.", replacement = "", 
                x = i)
            counts.list[[data.layer.name]] <- LayerData(object = query[[reference.assay]], 
                layer = i)
        }
        combined.ob <- CreateSeuratObject(counts = counts.list, 
            assay = reference.assay)
        for (i in Layers(object = combined.ob[[reference.assay]], 
            search = "counts")) {
            data.layer.name <- gsub(pattern = "counts.", replacement = "data.", 
                x = i)
            layer.data <- LayerData(object = combined.ob, layer = i)
            LayerData(object = combined.ob, layer = data.layer.name) <- layer.data
        }
        colnames(x = orig.loadings) <- paste0("ProjectPC_", 1:ncol(x = orig.loadings))
        combined.ob[["pcaproject"]] <- combined.pca
        Loadings(object = combined.ob[["pcaproject"]], projected = FALSE) <- orig.loadings[, 
            dims]
        Loadings(object = combined.ob[["pcaproject"]]) <- orig.loadings[, 
            dims]
    }
    if (reduction == "rpca") {
        if (is.null(x = reference.reduction)) {
            reference.reduction <- "pca"
            if (verbose) {
                message("Performing PCA on the provided reference using ", 
                  length(x = features), " features as input.")
            }
            if (normalization.method == "LogNormalize") {
                reference <- ScaleData(object = reference, features = features, 
                  do.scale = scale, verbose = verbose)
            }
            reference <- RunPCA(object = reference, npcs = npcs, 
                verbose = FALSE, features = features, approx = approx.pca)
        }
        if (verbose) {
            message("Performing PCA on the provided query using ", 
                length(x = features), " features as input.")
        }
        if (normalization.method == "LogNormalize") {
            query <- ScaleData(object = query, features = features, 
                do.scale = scale, verbose = verbose)
        }
        query <- RunPCA(object = query, npcs = ncol(x = reference[[reference.reduction]]), 
            reduction.name = reference.reduction, verbose = FALSE, 
            features = features, approx = approx.pca)
        combined.ob <- ReciprocalProject(object.1 = reference, 
            object.2 = query, reduction = reference.reduction, 
            dims = dims, projected.name = reduction, features = features, 
            do.scale = FALSE, do.center = FALSE, slot = "scale.data", 
            l2.norm = l2.norm, verbose = verbose)
        projected.pca <- ProjectCellEmbeddings(reference = reference, 
            reduction = reference.reduction, query = query, scale = scale, 
            normalization.method = normalization.method, dims = dims, 
            feature.mean = feature.mean, verbose = verbose)
        orig.embeddings <- Embeddings(object = reference[[reference.reduction]])[, 
            dims]
        orig.loadings <- Loadings(object = reference[[reference.reduction]])
        combined.pca <- CreateDimReducObject(embeddings = as.matrix(x = rbind(orig.embeddings, 
            projected.pca)), key = "ProjectPC_", assay = reference.assay)
        combined.ob[["pcaproject"]] <- combined.pca
        colnames(x = orig.loadings) <- paste0("ProjectPC_", 1:ncol(x = orig.loadings))
        Loadings(object = combined.ob[["pcaproject"]]) <- orig.loadings[, 
            dims]
        if (l2.norm) {
            l2.norm <- FALSE
            reduction <- "rpca.ref.l2"
            reduction.2 <- "rpca.query.l2"
        }
        else {
            reduction <- "rpca.ref"
            reduction.2 <- "rpca.query"
        }
        if (project.query) {
            reduction <- gsub(".ref", ".query", reduction)
            reduction.2 <- gsub(".query", ".ref", reduction.2)
        }
    }
    if (reduction == "cca") {
        if (normalization.method == "LogNormalize") {
            reference <- ScaleData(object = reference, features = features, 
                do.scale = scale, verbose = FALSE)
            query <- ScaleData(object = query, features = features, 
                do.scale = scale, verbose = FALSE)
        }
        combined.ob <- RunCCA(object1 = reference, object2 = query, 
            features = features, num.cc = max(dims), renormalize = FALSE, 
            rescale = FALSE, verbose = verbose)
        slot(object = combined.ob[["cca"]], name = "cell.embeddings") <- Embeddings(combined.ob[["cca"]])[, 
            dims]
        slot(object = combined.ob[["cca"]], name = "feature.loadings") <- Loadings(combined.ob[["cca"]])[, 
            dims]
        slot(object = combined.ob[["cca"]], name = "feature.loadings.projected") <- Loadings(object = combined.ob[["cca"]], 
            projected = TRUE)[, dims]
    }
    if (reduction == "lsiproject") {
        if (project.query) {
            projected.lsi <- ProjectSVD(reduction = query[[reference.reduction]], 
                data = GetAssayData(object = reference, assay = reference.assay, 
                  layer = "data"), mode = "lsi", do.center = FALSE, 
                do.scale = FALSE, use.original.stats = FALSE, 
                verbose = verbose)
            orig.embeddings <- Embeddings(object = query[[reference.reduction]])
            orig.loadings <- Loadings(object = query[[reference.reduction]])
        }
        else {
            projected.lsi <- ProjectSVD(reduction = reference[[reference.reduction]], 
                data = GetAssayData(object = query, assay = reference.assay, 
                  layer = "data"), mode = "lsi", do.center = FALSE, 
                do.scale = FALSE, use.original.stats = FALSE, 
                verbose = verbose)
            orig.embeddings <- Embeddings(object = reference[[reference.reduction]])
            orig.loadings <- Loadings(object = reference[[reference.reduction]])
        }
        combined.lsi <- CreateDimReducObject(embeddings = as.matrix(x = rbind(orig.embeddings, 
            projected.lsi))[, dims], key = "ProjectLSI_", assay = reference.assay)
        combined.ob <- merge(x = DietSeurat(object = reference), 
            y = DietSeurat(object = query))
        combined.ob[["lsiproject"]] <- combined.lsi
        colnames(x = orig.loadings) <- paste0("ProjectLSI_", 
            1:ncol(x = orig.loadings))
        Loadings(object = combined.ob[["lsiproject"]]) <- orig.loadings[, 
            dims]
    }
    if (l2.norm) {
        combined.ob <- L2Dim(object = combined.ob, reduction = reduction)
        reduction <- paste0(reduction, ".l2")
    }
    precomputed.neighbors <- list(ref.neighbors = NULL, query.neighbors = NULL)
    nn.idx1 <- NULL
    nn.idx2 <- NULL
    if (!is.null(x = mapping.score.k)) {
        if (verbose) {
            message("Finding query neighbors")
        }
        k.nn <- max(k.score, k.anchor)
        query.layers <- Layers(query, search = "data")
        query.neighbors.list <- vector("list", length(query.layers))
        query.neighbors.sub.list <- vector("list", length(query.layers))
        nn.idx2.list <- vector("list", length(query.layers))
        for (layer in seq_along(query.layers)) {
            cells2.i <- Cells(x = query, layer = query.layers[layer])
            query.subset <- subset(x = query, cells = cells2.i)
            layer_embeddings <- Embeddings(object = combined.ob[[reduction]])[colnames(x = query.subset), 
                ]
            query.neighbors <- NNHelper(data = layer_embeddings, 
                k = max(mapping.score.k, k.nn + 1), method = nn.method, 
                n.trees = n.trees, cache.index = TRUE)
            query.neighbors.sub <- query.neighbors
            slot(object = query.neighbors.sub, name = "nn.idx") <- slot(object = query.neighbors.sub, 
                name = "nn.idx")[, 1:(k.nn + 1)]
            slot(object = query.neighbors.sub, name = "nn.dist") <- slot(object = query.neighbors.sub, 
                name = "nn.dist")[, 1:(k.nn + 1)]
            query.neighbors.list[[layer]] <- query.neighbors
            query.neighbors.sub.list[[layer]] <- query.neighbors.sub
            nn.idx2.list[[layer]] <- Index(object = query.neighbors.sub)
        }
        precomputed.neighbors[["query.neighbors"]] <- query.neighbors.sub.list
        nn.idx2 <- nn.idx2.list
    }
    if (!is.null(x = reference.neighbors)) {
        precomputed.neighbors[["ref.neighbors"]] <- reference[[reference.neighbors]]
    }
    else {
        precomputed.neighbors[["ref.neighbors"]] <- NNHelper(data = Embeddings(combined.ob[[reduction]])[colnames(x = reference), 
            1:length(x = dims)], k = max(k.score, k.anchor) + 
            1, method = nn.method, cache.index = TRUE)
    }
    nn.idx1 <- Index(object = precomputed.neighbors[["ref.neighbors"]])
    anchors <- FindAnchors(object.pair = combined.ob, assay = c(reference.assay, 
        reference.assay), slot = "data", cells1 = colnames(x = reference), 
        cells2 = colnames(x = query), reduction = reduction, 
        reduction.2 = reduction.2, internal.neighbors = precomputed.neighbors, 
        dims = 1:length(x = dims), k.anchor = k.anchor, k.filter = k.filter, 
        k.score = k.score, max.features = max.features, nn.method = nn.method, 
        n.trees = n.trees, nn.idx1 = nn.idx1, nn.idx2 = nn.idx2, 
        eps = eps, projected = projected, verbose = verbose)
    reductions <- slot(object = combined.ob, name = "reductions")
    for (i in unique(x = c(reference.assay))) {
        dummy.assay <- paste0(i, "DUMMY")
        suppressWarnings(expr = combined.ob[[dummy.assay]] <- CreateDummyAssay(assay = combined.ob[[i]]))
        DefaultAssay(combined.ob) <- dummy.assay
        combined.ob[[i]] <- NULL
        suppressWarnings(expr = combined.ob[[i]] <- combined.ob[[dummy.assay]])
        DefaultAssay(combined.ob) <- i
        combined.ob[[dummy.assay]] <- NULL
    }
    slot(object = combined.ob, name = "reductions") <- reductions
    command <- LogSeuratCommand(object = combined.ob, return.command = TRUE)
    slot(command, name = "params")$reference.reduction <- reference.reduction.init
    anchor.set <- new(Class = "TransferAnchorSet", object.list = list(combined.ob), 
        reference.cells = colnames(x = reference), query.cells = colnames(x = query), 
        anchors = anchors, anchor.features = features, command = command)
    if (!is.null(x = precomputed.neighbors[["query.neighbors"]])) {
        slot(object = anchor.set, name = "neighbors") <- list(query.neighbors = query.neighbors.list)
    }
    return(anchor.set)
}

# Installed Seurat 5.4.0: FindWeights
function (object, reduction = NULL, assay = NULL, integration.name = "integrated", 
    dims = 1:10, features = NULL, k = 300, sd.weight = 1, nn.method = "annoy", 
    n.trees = 50, eps = 0, reverse = FALSE, verbose = TRUE) 
{
    if (verbose) {
        message("Finding integration vector weights")
    }
    if (is.null(x = reduction) & is.null(x = features)) {
        stop("Need to specify either dimension reduction object or a set of features")
    }
    assay <- assay %||% DefaultAssay(object = object)
    neighbors <- GetIntegrationData(object = object, integration.name = integration.name, 
        slot = "neighbors")
    nn.cells1 <- neighbors$cells1
    nn.cells2 <- neighbors$cells2
    anchors <- GetIntegrationData(object = object, integration.name = integration.name, 
        slot = "anchors")
    if (reverse) {
        anchors.cells2 <- nn.cells2[anchors[, "cell2"]]
        anchors.cells1 <- nn.cells1[anchors[, "cell1"]]
        to.keep <- !duplicated(x = anchors.cells1)
        anchors.cells1 <- anchors.cells1[to.keep]
        anchors.cells2 <- anchors.cells2[to.keep]
        if (length(anchors.cells1) < k || length(anchors.cells2) < 
            k) {
            stop("Number of anchor cells is less than k.weight. Consider lowering k.weight to less than ", 
                min(length(anchors.cells1), length(anchors.cells2)), 
                " or increase k.anchor.")
        }
        if (is.null(x = features)) {
            data.use <- Embeddings(object = reduction)[nn.cells1, 
                dims]
            data.use.query <- Embeddings(object = reduction)[nn.cells2, 
                dims]
        }
        else {
            data.use <- t(x = GetAssayData(object = object, layer = "data", 
                assay = assay)[features, nn.cells1])
            data.use.query <- t(x = GetAssayData(object = object, 
                layer = "data", assay = assay)[features, nn.cells2])
        }
        knn_2_2 <- NNHelper(data = data.use[anchors.cells1, ], 
            query = data.use.query, k = k, method = nn.method, 
            n.trees = n.trees, eps = eps)
    }
    else {
        anchors.cells2 <- unique(x = nn.cells2[anchors[, "cell2"]])
        if (length(anchors.cells2) < k) {
            stop("Number of anchor cells is less than k.weight. Consider lowering k.weight to less than ", 
                length(anchors.cells2), " or increase k.anchor.")
        }
        if (is.null(x = features)) {
            data.use <- Embeddings(reduction)[nn.cells2, dims]
        }
        else {
            data.use <- t(x = GetAssayData(object = object, layer = "data", 
                assay = assay)[features, nn.cells2])
        }
        knn_2_2 <- NNHelper(data = data.use[anchors.cells2, ], 
            query = data.use, k = k, method = nn.method, n.trees = n.trees, 
            eps = eps)
    }
    distances <- Distances(object = knn_2_2)
    distances <- 1 - (distances/distances[, ncol(x = distances)])
    cell.index <- Indices(object = knn_2_2)
    integration.matrix <- GetIntegrationData(object = object, 
        integration.name = integration.name, slot = "integration.matrix")
    weights <- FindWeightsC(cells2 = 0:(length(x = nn.cells2) - 
        1), distances = as.matrix(x = distances), anchor_cells2 = anchors.cells2, 
        integration_matrix_rownames = rownames(x = integration.matrix), 
        cell_index = cell.index, anchor_score = anchors[, "score"], 
        min_dist = 0, sd = sd.weight, display_progress = verbose)
    object <- SetIntegrationData(object = object, integration.name = integration.name, 
        slot = "weights", new.data = weights)
    return(object)
}

# Installed Seurat 5.4.0: PrepDR
function (object, features = NULL, slot = "scale.data", verbose = TRUE) 
{
    if (length(x = VariableFeatures(object = object)) == 0 && 
        is.null(x = features)) {
        stop("Variable features haven't been set. Run FindVariableFeatures() or provide a vector of feature names.")
    }
    data.use <- GetAssayData(object = object, layer = slot)
    if (nrow(x = data.use) == 0 && slot == "scale.data") {
        stop("Data has not been scaled. Please run ScaleData and retry")
    }
    features <- features %||% VariableFeatures(object = object)
    features.keep <- unique(x = features[features %in% rownames(x = data.use)])
    if (length(x = features.keep) < length(x = features)) {
        features.exclude <- setdiff(x = features, y = features.keep)
        if (verbose) {
            warning(paste0("The following ", length(x = features.exclude), 
                " features requested have not been scaled (running reduction without them): ", 
                paste0(features.exclude, collapse = ", ")))
        }
    }
    features <- features.keep
    if (inherits(x = data.use, what = "dgCMatrix")) {
        features.var <- RowVarSparse(mat = data.use[features, 
            ])
    }
    else {
        features.var <- RowVar(x = data.use[features, ])
    }
    features.keep <- features[features.var > 0]
    if (length(x = features.keep) < length(x = features)) {
        features.exclude <- setdiff(x = features, y = features.keep)
        if (verbose) {
            warning(paste0("The following ", length(x = features.exclude), 
                " features requested have zero variance (running reduction without them): ", 
                paste0(features.exclude, collapse = ", ")))
        }
    }
    features <- features.keep
    features <- features[!is.na(x = features)]
    data.use <- data.use[features, ]
    return(data.use)
}

# Installed Seurat 5.4.0: ProjectCellEmbeddings.Assay
function (query, reference, reference.assay = NULL, reduction = "pca", 
    dims = 1:50, scale = TRUE, normalization.method = NULL, verbose = TRUE, 
    nCount_UMI = NULL, feature.mean = NULL, feature.sd = NULL, 
    ...) 
{
    features <- Reduce(f = intersect, x = list(rownames(x = Loadings(object = reference[[reduction]])), 
        rownames(x = reference[[reference.assay]]), rownames(x = query)))
    if (normalization.method == "SCT") {
        slot <- "counts"
    }
    else {
        slot <- "data"
    }
    proj.pca <- ProjectCellEmbeddings(query = GetAssayData(object = query, 
        layer = slot), reference = reference, reference.assay = reference.assay, 
        reduction = reduction, dims = dims, scale = scale, normalization.method = normalization.method, 
        verbose = verbose, features = features, nCount_UMI = nCount_UMI, 
        feature.mean = feature.mean, feature.sd = feature.sd)
    return(proj.pca)
}

# Installed Seurat 5.4.0: ProjectCellEmbeddings.Seurat
function (query, reference, query.assay = NULL, reference.assay = NULL, 
    reduction = "pca", dims = 1:50, normalization.method = c("LogNormalize", 
        "SCT"), scale = TRUE, verbose = TRUE, nCount_UMI = NULL, 
    feature.mean = NULL, feature.sd = NULL, ...) 
{
    if (verbose) {
        message("Projecting cell embeddings")
    }
    normalization.method <- match.arg(arg = normalization.method)
    query.assay <- query.assay %||% DefaultAssay(object = query)
    reference.assay <- reference.assay %||% DefaultAssay(object = reference)
    if (normalization.method == "SCT") {
        if (!IsSCT(assay = reference[[reference.assay]])) {
            stop("reference in ", reference.assay, " assay does not have a SCT model")
        }
        reference.model.num <- length(slot(object = reference[[reference.assay]], 
            name = "SCTModel.list"))
        if (reference.model.num > 1) {
            stop("Given reference assay (", reference.assay, 
                ") has ", reference.model.num, " reference sct models. Please provide a reference assay with a ", 
                " single reference sct model.", call. = FALSE)
        }
        else if (reference.model.num == 0) {
            stop("Given reference assay (", reference.assay, 
                ") doesn't contain a reference SCT model.")
        }
    }
    proj.pca <- ProjectCellEmbeddings(query = query[[query.assay]], 
        reference = reference, reference.assay = reference.assay, 
        reduction = reduction, dims = dims, scale = scale, normalization.method = normalization.method, 
        verbose = verbose, nCount_UMI = nCount_UMI, feature.mean = feature.mean, 
        feature.sd = feature.sd)
    return(proj.pca)
}

# Installed Seurat 5.4.0: ProjectCellEmbeddings.default
function (query, reference, reference.assay = NULL, reduction = "pca", 
    dims = 1:50, scale = TRUE, normalization.method = NULL, verbose = TRUE, 
    features = NULL, nCount_UMI = NULL, feature.mean = NULL, 
    feature.sd = NULL, ...) 
{
    features <- features %||% rownames(x = Loadings(object = reference[[reduction]]))
    if (normalization.method == "SCT") {
        reference.SCT.model <- slot(object = reference[[reference.assay]], 
            name = "SCTModel.list")[[1]]
        query <- FetchResiduals_reference(object = query, reference.SCT.model = reference.SCT.model, 
            features = features, nCount_UMI = nCount_UMI)
    }
    else {
        query <- query[features, ]
        if (inherits(x = reference[[reference.assay]], what = "Assay5")) {
            reference.data.list <- c()
            for (i in Layers(object = reference[[reference.assay]], 
                search = "data")) {
                reference.data.list[[i]] <- LayerData(object = reference[[reference.assay]], 
                  layer = i)[features, ]
            }
            reference.data <- do.call(cbind, reference.data.list)
        }
        else {
            reference.data <- GetAssayData(object = reference, 
                assay = reference.assay, layer = "data")[features, 
                ]
        }
        if (is.null(x = feature.mean)) {
            if (inherits(x = reference.data, what = "dgCMatrix")) {
                feature.mean <- RowMeanSparse(mat = reference.data)
            }
            else if (inherits(x = reference.data, what = "IterableMatrix")) {
                bp.stats <- BPCells::matrix_stats(matrix = reference.data, 
                  row_stats = "variance")
                feature.mean <- bp.stats$row_stats["mean", ]
            }
            else {
                feature.mean <- rowMeans2(x = reference.data)
            }
            if (scale) {
                if (inherits(x = reference.data, what = "IterableMatrix")) {
                  feature.sd <- sqrt(bp.stats$row_stats["variance", 
                    ])
                }
                else {
                  feature.sd <- sqrt(x = RowVarSparse(mat = as.sparse(reference.data)))
                }
                feature.sd[is.na(x = feature.sd)] <- 1
                feature.sd[feature.sd == 0] <- 1
            }
            else {
                feature.sd <- rep(x = 1, nrow(x = reference.data))
            }
            feature.mean[is.na(x = feature.mean)] <- 1
        }
        store.names <- dimnames(x = query)
        if (is.numeric(x = feature.mean)) {
            query <- FastSparseRowScaleWithKnownStats(mat = as.sparse(x = query), 
                mu = feature.mean, sigma = feature.sd, display_progress = FALSE)
        }
        dimnames(x = query) <- store.names
    }
    ref.feature.loadings <- Loadings(object = reference[[reduction]])[features, 
        dims]
    proj.pca <- t(crossprod(x = ref.feature.loadings, y = query))
    return(proj.pca)
}

# Installed Seurat 5.4.0: RunPCA.default
function (object, assay = NULL, npcs = 50, rev.pca = FALSE, weight.by.var = TRUE, 
    verbose = TRUE, ndims.print = 1:5, nfeatures.print = 30, 
    reduction.key = "PC_", seed.use = 42, approx = TRUE, ...) 
{
    if (!is.null(x = seed.use)) {
        set.seed(seed = seed.use)
    }
    if (inherits(x = object, what = "matrix")) {
        RowVar.function <- RowVar
        svd.function <- irlba
    }
    else if (inherits(x = object, what = "dgCMatrix")) {
        RowVar.function <- RowVarSparse
        svd.function <- irlba
    }
    else if (inherits(x = object, what = "IterableMatrix")) {
        RowVar.function <- function(x) {
            return(BPCells::matrix_stats(matrix = x, row_stats = "variance")$row_stats["variance", 
                ])
        }
        svd.function <- function(A, nv, ...) BPCells::svds(A = A, 
            k = nv)
    }
    if (rev.pca) {
        npcs <- min(npcs, ncol(x = object) - 1)
        pca.results <- svd.function(A = object, nv = npcs, ...)
        total.variance <- sum(RowVar.function(x = t(x = object)))
        sdev <- pca.results$d/sqrt(max(1, nrow(x = object) - 
            1))
        if (weight.by.var) {
            feature.loadings <- pca.results$u %*% diag(pca.results$d)
        }
        else {
            feature.loadings <- pca.results$u
        }
        cell.embeddings <- pca.results$v
    }
    else {
        total.variance <- sum(RowVar.function(x = object))
        if (approx) {
            npcs <- min(npcs, nrow(x = object) - 1)
            pca.results <- svd.function(A = t(x = object), nv = npcs, 
                ...)
            feature.loadings <- pca.results$v
            sdev <- pca.results$d/sqrt(max(1, ncol(object) - 
                1))
            if (weight.by.var) {
                cell.embeddings <- pca.results$u %*% diag(pca.results$d)
            }
            else {
                cell.embeddings <- pca.results$u
            }
        }
        else {
            npcs <- min(npcs, nrow(x = object))
            pca.results <- prcomp(x = t(object), rank. = npcs, 
                ...)
            feature.loadings <- pca.results$rotation
            sdev <- pca.results$sdev
            if (weight.by.var) {
                cell.embeddings <- pca.results$x
            }
            else {
                cell.embeddings <- pca.results$x/(pca.results$sdev[1:npcs] * 
                  sqrt(x = ncol(x = object) - 1))
            }
        }
    }
    rownames(x = feature.loadings) <- rownames(x = object)
    colnames(x = feature.loadings) <- paste0(reduction.key, 1:npcs)
    rownames(x = cell.embeddings) <- colnames(x = object)
    colnames(x = cell.embeddings) <- colnames(x = feature.loadings)
    reduction.data <- CreateDimReducObject(embeddings = cell.embeddings, 
        loadings = feature.loadings, assay = assay, stdev = sdev, 
        key = reduction.key, misc = list(total.variance = total.variance))
    if (verbose) {
        msg <- capture.output(print(x = reduction.data, dims = ndims.print, 
            nfeatures = nfeatures.print))
        message(paste(msg, collapse = "\n"))
    }
    return(reduction.data)
}

# Installed Seurat 5.4.0: ScaleData.default
function (object, features = NULL, vars.to.regress = NULL, latent.data = NULL, 
    split.by = NULL, model.use = "linear", use.umi = FALSE, do.scale = TRUE, 
    do.center = TRUE, scale.max = 10, block.size = 1000, min.cells.to.block = 3000, 
    verbose = TRUE, ...) 
{
    CheckDots(...)
    features <- features %||% rownames(x = object)
    features <- as.vector(x = intersect(x = features, y = rownames(x = object)))
    object <- object[features, , drop = FALSE]
    object.names <- dimnames(x = object)
    min.cells.to.block <- min(min.cells.to.block, ncol(x = object))
    suppressWarnings(expr = Parenting(parent.find = "ScaleData.Assay", 
        features = features, min.cells.to.block = min.cells.to.block))
    split.by <- split.by %||% TRUE
    split.cells <- split(x = colnames(x = object), f = split.by)
    CheckGC()
    if (!is.null(x = vars.to.regress)) {
        if (is.null(x = latent.data)) {
            latent.data <- data.frame(row.names = colnames(x = object))
        }
        else {
            latent.data <- latent.data[colnames(x = object), 
                , drop = FALSE]
            rownames(x = latent.data) <- colnames(x = object)
        }
        if (any(vars.to.regress %in% rownames(x = object))) {
            latent.data <- cbind(latent.data, t(x = object[vars.to.regress[vars.to.regress %in% 
                rownames(x = object)], , drop = FALSE]))
        }
        notfound <- setdiff(x = vars.to.regress, y = colnames(x = latent.data))
        if (length(x = notfound) == length(x = vars.to.regress)) {
            stop("None of the requested variables to regress are present in the object.", 
                call. = FALSE)
        }
        else if (length(x = notfound) > 0) {
            warning("Requested variables to regress not in object: ", 
                paste(notfound, collapse = ", "), call. = FALSE, 
                immediate. = TRUE)
            vars.to.regress <- colnames(x = latent.data)
        }
        if (verbose) {
            message("Regressing out ", paste(vars.to.regress, 
                collapse = ", "))
        }
        chunk.points <- ChunkPoints(dsize = nrow(x = object), 
            csize = block.size)
        if (nbrOfWorkers() > 1) {
            chunks <- expand.grid(names(x = split.cells), 1:ncol(x = chunk.points), 
                stringsAsFactors = FALSE)
            object <- future_lapply(X = 1:nrow(x = chunks), FUN = function(i) {
                row <- chunks[i, ]
                group <- row[[1]]
                index <- as.numeric(x = row[[2]])
                return(RegressOutMatrix(data.expr = object[chunk.points[1, 
                  index]:chunk.points[2, index], split.cells[[group]], 
                  drop = FALSE], latent.data = latent.data[split.cells[[group]], 
                  , drop = FALSE], features.regress = features, 
                  model.use = model.use, use.umi = use.umi, verbose = FALSE))
            })
            if (length(x = split.cells) > 1) {
                merge.indices <- lapply(X = 1:length(x = split.cells), 
                  FUN = seq.int, to = length(x = object), by = length(x = split.cells))
                object <- lapply(X = merge.indices, FUN = function(x) {
                  return(do.call(what = "rbind", args = object[x]))
                })
                object <- do.call(what = "cbind", args = object)
            }
            else {
                object <- do.call(what = "rbind", args = object)
            }
        }
        else {
            object <- lapply(X = names(x = split.cells), FUN = function(x) {
                if (verbose && length(x = split.cells) > 1) {
                  message("Regressing out variables from split ", 
                    x)
                }
                return(RegressOutMatrix(data.expr = object[, 
                  split.cells[[x]], drop = FALSE], latent.data = latent.data[split.cells[[x]], 
                  , drop = FALSE], features.regress = features, 
                  model.use = model.use, use.umi = use.umi, verbose = verbose))
            })
            object <- do.call(what = "cbind", args = object)
        }
        dimnames(x = object) <- object.names
        CheckGC()
    }
    if (verbose && (do.scale || do.center)) {
        msg <- paste(na.omit(object = c(ifelse(test = do.center, 
            yes = "centering", no = NA_character_), ifelse(test = do.scale, 
            yes = "scaling", no = NA_character_))), collapse = " and ")
        msg <- paste0(toupper(x = substr(x = msg, start = 1, 
            stop = 1)), substr(x = msg, start = 2, stop = nchar(x = msg)), 
            " data matrix")
        message(msg)
    }
    if (inherits(x = object, what = c("dgCMatrix", "dgTMatrix"))) {
        scale.function <- FastSparseRowScale
    }
    else {
        object <- as.matrix(x = object)
        scale.function <- FastRowScale
    }
    if (nbrOfWorkers() > 1) {
        blocks <- ChunkPoints(dsize = length(x = features), csize = block.size)
        chunks <- expand.grid(names(x = split.cells), 1:ncol(x = blocks), 
            stringsAsFactors = FALSE)
        scaled.data <- future_lapply(X = 1:nrow(x = chunks), 
            FUN = function(index) {
                row <- chunks[index, ]
                group <- row[[1]]
                block <- as.vector(x = blocks[, as.numeric(x = row[[2]])])
                arg.list <- list(mat = object[features[block[1]:block[2]], 
                  split.cells[[group]], drop = FALSE], scale = do.scale, 
                  center = do.center, scale_max = scale.max, 
                  display_progress = FALSE)
                arg.list <- arg.list[intersect(x = names(x = arg.list), 
                  y = names(x = formals(fun = scale.function)))]
                data.scale <- do.call(what = scale.function, 
                  args = arg.list)
                dimnames(x = data.scale) <- dimnames(x = object[features[block[1]:block[2]], 
                  split.cells[[group]]])
                suppressWarnings(expr = data.scale[is.na(x = data.scale)] <- 0)
                CheckGC()
                return(data.scale)
            })
        if (length(x = split.cells) > 1) {
            merge.indices <- lapply(X = 1:length(x = split.cells), 
                FUN = seq.int, to = length(x = scaled.data), 
                by = length(x = split.cells))
            scaled.data <- lapply(X = merge.indices, FUN = function(x) {
                return(suppressWarnings(expr = do.call(what = "rbind", 
                  args = scaled.data[x])))
            })
            scaled.data <- suppressWarnings(expr = do.call(what = "cbind", 
                args = scaled.data))
        }
        else {
            suppressWarnings(expr = scaled.data <- do.call(what = "rbind", 
                args = scaled.data))
        }
    }
    else {
        scaled.data <- matrix(data = NA_real_, nrow = nrow(x = object), 
            ncol = ncol(x = object), dimnames = object.names)
        max.block <- ceiling(x = length(x = features)/block.size)
        for (x in names(x = split.cells)) {
            if (verbose) {
                if (length(x = split.cells) > 1 && (do.scale || 
                  do.center)) {
                  message(gsub(pattern = "matrix", replacement = "from split ", 
                    x = msg), x)
                }
                pb <- txtProgressBar(min = 0, max = max.block, 
                  style = 3, file = stderr())
            }
            for (i in 1:max.block) {
                my.inds <- ((block.size * (i - 1)):(block.size * 
                  i - 1)) + 1
                my.inds <- my.inds[my.inds <= length(x = features)]
                arg.list <- list(mat = object[features[my.inds], 
                  split.cells[[x]], drop = FALSE], scale = do.scale, 
                  center = do.center, scale_max = scale.max, 
                  display_progress = FALSE)
                arg.list <- arg.list[intersect(x = names(x = arg.list), 
                  y = names(x = formals(fun = scale.function)))]
                data.scale <- do.call(what = scale.function, 
                  args = arg.list)
                dimnames(x = data.scale) <- dimnames(x = object[features[my.inds], 
                  split.cells[[x]]])
                scaled.data[features[my.inds], split.cells[[x]]] <- data.scale
                rm(data.scale)
                CheckGC()
                if (verbose) {
                  setTxtProgressBar(pb = pb, value = i)
                }
            }
            if (verbose) {
                close(con = pb)
            }
        }
    }
    dimnames(x = scaled.data) <- object.names
    scaled.data[is.na(x = scaled.data)] <- 0
    CheckGC()
    return(scaled.data)
}

# Installed Seurat 5.4.0: ScoreAnchors
function (object, assay = NULL, integration.name = "integrated", 
    verbose = TRUE, k.score = 30) 
{
    assay <- assay %||% DefaultAssay(object = object)
    anchor.df <- as.data.frame(x = GetIntegrationData(object = object, 
        integration.name = integration.name, slot = "anchors"))
    neighbors <- GetIntegrationData(object = object, integration.name = integration.name, 
        slot = "neighbors")
    offset <- length(x = neighbors$cells1)
    indices.aa <- Indices(object = neighbors$nnaa)
    indices.bb <- Indices(object = neighbors$nnbb)
    indices.ab <- Indices(object = neighbors$nnab)
    indices.ba <- Indices(object = neighbors$nnba)
    nbrsetA <- function(x) c(indices.aa[x, 1:k.score], indices.ab[x, 
        1:k.score] + offset)
    nbrsetB <- function(x) c(indices.ba[x, 1:k.score], indices.bb[x, 
        1:k.score] + offset)
    anchor.new <- data.frame(cell1 = anchor.df[, 1], cell2 = anchor.df[, 
        2], score = mapply(FUN = function(x, y) {
        length(x = intersect(x = nbrsetA(x = x), nbrsetB(x = y)))
    }, anchor.df[, 1], anchor.df[, 2]))
    max.score <- quantile(anchor.new$score, 0.9)
    min.score <- quantile(anchor.new$score, 0.01)
    anchor.new$score <- anchor.new$score - min.score
    anchor.new$score <- anchor.new$score/(max.score - min.score)
    anchor.new$score[anchor.new$score > 1] <- 1
    anchor.new$score[anchor.new$score < 0] <- 0
    anchor.new <- as.matrix(x = anchor.new)
    object <- SetIntegrationData(object = object, integration.name = integration.name, 
        slot = "anchors", new.data = anchor.new)
    return(object)
}

# Installed Seurat 5.4.0: TransferData
function (anchorset, refdata, reference = NULL, query = NULL, 
    query.assay = NULL, weight.reduction = "pcaproject", l2.norm = FALSE, 
    dims = NULL, k.weight = 50, sd.weight = 1, eps = 0, n.trees = 50, 
    verbose = TRUE, slot = "data", prediction.assay = FALSE, 
    only.weights = FALSE, store.weights = TRUE) 
{
    combined.ob <- slot(object = anchorset, name = "object.list")[[1]]
    anchors <- slot(object = anchorset, name = "anchors")
    reference.cells <- slot(object = anchorset, name = "reference.cells")
    query.cells <- slot(object = anchorset, name = "query.cells")
    if (!is.null(query)) {
        query.assay <- query.assay %||% DefaultAssay(query)
    }
    label.transfer <- list()
    ValidateParams_TransferData(anchorset = anchorset, combined.ob = combined.ob, 
        anchors = anchors, reference.cells = reference.cells, 
        query.cells = query.cells, refdata = refdata, reference = reference, 
        query = query, query.assay = query.assay, weight.reduction = weight.reduction, 
        l2.norm = l2.norm, dims = dims, k.weight = k.weight, 
        sd.weight = sd.weight, eps = eps, n.trees = n.trees, 
        verbose = verbose, only.weights = only.weights, slot = slot, 
        prediction.assay = prediction.assay, label.transfer = label.transfer)
    if (!inherits(x = weight.reduction, what = "DimReduc") && 
        weight.reduction == "pca") {
        if (verbose) {
            message("Running PCA on query dataset")
        }
        features <- slot(object = anchorset, name = "anchor.features")
        query.ob <- query
        DefaultAssay(query.ob) <- query.assay
        query.ob <- ScaleData(object = query.ob, features = features, 
            verbose = FALSE)
        query.ob <- RunPCA(object = query.ob, npcs = max(dims), 
            features = features, verbose = FALSE)
        query.pca <- Embeddings(query.ob[["pca"]])
        rownames(x = query.pca) <- paste0(rownames(x = query.pca), 
            "_query")
        ref.pca <- matrix(data = 0, nrow = length(x = reference.cells), 
            ncol = ncol(x = query.pca), dimnames = list(reference.cells, 
                colnames(x = query.pca)))
        rm(query.ob)
        combined.pca.embeddings <- rbind(ref.pca, query.pca)[colnames(x = combined.ob), 
            ]
        combined.pca <- CreateDimReducObject(embeddings = combined.pca.embeddings, 
            key = "PC_", assay = DefaultAssay(object = combined.ob))
        combined.ob[["pca"]] <- combined.pca
        if (l2.norm) {
            combined.ob <- L2Dim(object = combined.ob, reduction = "pca")
        }
    }
    if (!inherits(x = weight.reduction, what = "DimReduc") && 
        weight.reduction == "lsi") {
        if (!("lsi" %in% Reductions(object = query))) {
            stop("Requested lsi for weight.reduction, but lsi not stored in query object.")
        }
        else {
            weight.reduction <- query[["lsi"]]
        }
    }
    if (inherits(x = weight.reduction, what = "DimReduc")) {
        weight.reduction <- RenameCells(object = weight.reduction, 
            new.names = paste0(Cells(x = weight.reduction), "_query"))
    }
    else {
        if (l2.norm) {
            weight.reduction.l2 <- paste0(weight.reduction, ".l2")
            if (weight.reduction.l2 %in% Reductions(object = combined.ob)) {
                combined.ob <- L2Dim(object = combined.ob, reduction = weight.reduction)
            }
            weight.reduction <- weight.reduction.l2
        }
        weight.reduction <- combined.ob[[weight.reduction]]
    }
    dims <- dims %||% seq_len(length.out = ncol(x = weight.reduction))
    if (max(dims) > ncol(x = weight.reduction)) {
        stop("dims is larger than the number of available dimensions in ", 
            "weight.reduction (", ncol(x = weight.reduction), 
            ").", call. = FALSE)
    }
    combined.ob <- SetIntegrationData(object = combined.ob, integration.name = "integrated", 
        slot = "anchors", new.data = anchors)
    combined.ob <- SetIntegrationData(object = combined.ob, integration.name = "integrated", 
        slot = "neighbors", new.data = list(cells1 = reference.cells, 
            cells2 = query.cells))
    combined.ob <- FindIntegrationMatrix(object = combined.ob, 
        verbose = verbose)
    combined.ob <- FindWeights(object = combined.ob, reduction = weight.reduction, 
        dims = dims, k = k.weight, sd.weight = sd.weight, eps = eps, 
        n.trees = n.trees, verbose = verbose)
    weights <- GetIntegrationData(object = combined.ob, integration.name = "integrated", 
        slot = "weights")
    if (only.weights) {
        if (is.null(x = query)) {
            return(weights)
        }
        else {
            slot(object = query, name = "tools")[["TransferData"]] <- list(weights.matrix = weights)
            return(query)
        }
    }
    anchors <- as.data.frame(x = anchors)
    query.cells <- unname(obj = sapply(X = query.cells, FUN = function(x) gsub(pattern = "_query", 
        replacement = "", x = x)))
    transfer.results <- list()
    for (rd in 1:length(x = refdata)) {
        if (isFALSE(x = refdata[[rd]])) {
            transfer.results[[rd]] <- NULL
            next
        }
        rd.name <- names(x = refdata)[rd]
        if (label.transfer[[rd]]) {
            anchors$id1 <- refdata[[rd]][anchors[, "cell1"]]
            reference.ids <- factor(x = anchors$id1, levels = unique(x = refdata[[rd]]))
            possible.ids <- levels(x = reference.ids)
            prediction.mat <- matrix(nrow = nrow(x = anchors), 
                ncol = length(x = possible.ids), data = 0)
            for (i in 1:length(x = possible.ids)) {
                prediction.mat[which(reference.ids == possible.ids[i]), 
                  i] = 1
            }
            if (verbose) {
                message("Predicting cell labels")
            }
            prediction.scores <- t(x = weights) %*% prediction.mat
            colnames(x = prediction.scores) <- possible.ids
            rownames(x = prediction.scores) <- query.cells
            if ("bridge.sets" %in% names(anchorset@weight.reduction@misc)) {
                bridge.weight <- anchorset@weight.reduction@misc$bridge.sets
                bridge.prediction.matrix <- as.sparse(x = dummy_cols(refdata[[rd]][bridge.weight$bridge.ref_anchor])[, 
                  -1])
                colnames(bridge.prediction.matrix) <- gsub(pattern = ".data_", 
                  replacement = "", x = colnames(bridge.prediction.matrix))
                extra.id <- setdiff(possible.ids, colnames(bridge.prediction.matrix))
                if (length(extra.id) > 0) {
                  extra.prediction <- as.sparse(x = matrix(data = 0, 
                    nrow = nrow(bridge.prediction.matrix), ncol = length(extra.id)))
                  colnames(extra.prediction) <- extra.id
                  bridge.prediction.matrix <- cbind(bridge.prediction.matrix, 
                    extra.prediction)
                }
                bridge.prediction.matrix <- bridge.prediction.matrix[, 
                  possible.ids, drop = FALSE]
                bridge.prediction.scores <- t(bridge.weight$query.weights) %*% 
                  (t(bridge.weight$bridge.weights) %*% bridge.prediction.matrix)[bridge.weight$query.ref_anchor, 
                    ]
                prediction.scores <- (prediction.scores + bridge.prediction.scores)/2
                prediction.scores <- as.matrix(x = prediction.scores)
            }
            prediction.ids <- possible.ids[apply(X = prediction.scores, 
                MARGIN = 1, FUN = which.max)]
            prediction.ids <- as.character(prediction.ids)
            prediction.max <- apply(X = prediction.scores, MARGIN = 1, 
                FUN = max)
            if (is.null(x = query)) {
                prediction.scores <- cbind(prediction.scores, 
                  max = prediction.max)
            }
            predictions <- data.frame(predicted.id = prediction.ids, 
                prediction.score = as.matrix(prediction.scores), 
                row.names = query.cells, stringsAsFactors = FALSE)
            if (prediction.assay || !is.null(x = query)) {
                predictions <- CreateAssayObject(data = t(x = as.matrix(x = prediction.scores)), 
                  check.matrix = FALSE)
                Key(object = predictions) <- Key(paste0("predictionscore", 
                  rd.name), quiet = TRUE)
            }
            if (is.null(x = query)) {
                transfer.results[[rd]] <- predictions
            }
            else {
                query <- AddMetaData(object = query, metadata = prediction.max, 
                  col.name = paste0("predicted.", rd.name, ".score"))
                query <- AddMetaData(object = query, metadata = prediction.ids, 
                  col.name = paste0("predicted.", rd.name))
                query[[paste0("prediction.score.", rd.name)]] <- predictions
            }
        }
        else {
            reference.cell.indices <- reference.cells[anchors$cell1]
            refdata.anchors <- refdata[[rd]][, reference.cell.indices]
            nfeatures <- nrow(x = refdata[[rd]])
            if (verbose) {
                message(paste0("Transfering ", nfeatures, " features onto reference data"))
            }
            new.data <- refdata.anchors %*% weights
            rownames(x = new.data) <- rownames(x = refdata[[rd]])
            colnames(x = new.data) <- query.cells
            if (inherits(x = new.data, what = "Matrix")) {
                new.data <- as.sparse(x = new.data)
            }
            if (slot == "counts") {
                new.assay <- CreateAssayObject(counts = new.data, 
                  check.matrix = FALSE)
            }
            else if (slot == "data") {
                new.assay <- CreateAssayObject(data = new.data, 
                  check.matrix = FALSE)
            }
            Key(object = new.assay) <- Key(rd.name, quiet = TRUE)
            if (is.null(x = query)) {
                transfer.results[[rd]] <- new.assay
            }
            else {
                if (rd.name %in% Assays(object = query)) {
                  message(rd.name, " already present in query. ", 
                    "Storing as ", paste0("predicted_", rd.name))
                  rd.name <- paste0("predicted_", rd.name)
                }
                query[[rd.name]] <- new.assay
            }
        }
    }
    if (is.null(x = query)) {
        names(x = transfer.results) <- names(x = refdata)
        if (length(x = transfer.results) == 1) {
            transfer.results <- transfer.results[[1]]
        }
        return(transfer.results)
    }
    else {
        if (store.weights) {
            slot(object = query, name = "tools")[["TransferData"]] <- list(weights.matrix = weights)
        }
        return(query)
    }
}
