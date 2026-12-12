"""R oracles for the Seurat 6.0.1 scSLIDE batch 2 ports (sc_sample_density).

One module-scoped R run executes unmodified Seurat 6 code in the sctidy conda
R (the sctidy-env Rscript, ``SCTIDY_RSCRIPT``: R 4.6.2, Seurat 6.0.1,
SeuratObject 5.4.0, pls 2.9.0, RANN, irlba 2.4.1) on fixed-seed synthetic
data and writes every reference to a temporary directory; the tests compare
the Python ports against it.  Tests skip only when that Rscript or
Seurat >= 6 is unavailable.  R is a test oracle only.

Exact-NN boundary: ``FindModalityWeights`` / ``MultiModalNN`` hard-code
``method = "annoy"``.  For the exact oracles the R script replaces the
internal ``Seurat:::NNHelper`` with a RANN (exact kd-tree) version via
``assignInNamespace`` (test-only; restored afterwards).  An unpatched Annoy run
is compared statistically.  Measured errors are printed as ``ORACLE`` lines
(run pytest with ``-s`` to log them).
"""
from tests import _paths
import functools
import os
import subprocess
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import io as spio
from scipy import sparse

from sctidy.stats import sample_density as ssd
from sctidy._r.random import _RUnif, _sample_prob
from sctidy.stats._scslide_core import _leverage_score, _scale_rows

RSCRIPT = _paths.RSCRIPT


def _env():
    env = {k: v for k, v in os.environ.items() if k in ('PATH', 'HOME', 'TMPDIR')}
    env.update(LC_ALL='C', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    return env


@functools.lru_cache(maxsize=1)
def _seurat_major():
    if not os.path.exists(RSCRIPT):
        return None
    try:
        out = subprocess.run([RSCRIPT, '--vanilla', '-e', 'cat(as.character(packageVersion("Seurat")))'],
                             capture_output=True, text=True, timeout=300, env=_env())
        return int(out.stdout.strip().split('.')[0])
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


pytestmark = pytest.mark.skipif((_seurat_major() or 0) < 6,
                                reason='sctidy Rscript with Seurat >= 6 unavailable')


def _report(name, ours, ref):
    ours = np.asarray(ours, dtype=float)
    ref = np.asarray(ref, dtype=float)
    abs_err = np.nanmax(np.abs(ours - ref)) if ours.size else 0.0
    denom = np.where(np.abs(ref) > 0, np.abs(ref), np.nan)
    rel = np.nanmax(np.abs(ours - ref) / denom) if np.isfinite(denom).any() else 0.0
    print(f'ORACLE {name}: max_abs={abs_err:.3e} max_rel={rel:.3e}')
    return abs_err, rel


def _check_wnn_dist(name, ours, ref):
    """WNN distance is sqrt(clip((1 - affinity) / 2, 0, 1)).

    Near affinity 1 the square root turns ~1e-16 affinity rounding into ~1e-8
    distance differences, so the agreement is asserted on the squared distance
    (the affinity scale); the raw distance is held to sqrt(eps)-level atol.
    """
    _report(name + ' (distance)', ours, ref)
    _report(name + ' (squared distance)', ours ** 2, ref ** 2)
    np.testing.assert_allclose(ours ** 2, ref ** 2, rtol=1e-9, atol=1e-14)
    np.testing.assert_allclose(ours, ref, rtol=1e-9, atol=5e-8)


# ---------------------------------------------------------------------------
# synthetic data (fixed seeds)
# ---------------------------------------------------------------------------
def _make_data():
    rng = np.random.default_rng(20261123)
    n_genes = 120
    sizes = {'D_1': 99, 'D_2': 99, 'D_3': 99, 'D_4': 99, 'D_5': 98, 'D_6': 98, 'D_7': 8}
    donor = np.concatenate([[d] * n for d, n in sizes.items()])
    rng.shuffle(donor)
    n = len(donor)
    severity = dict(zip(sizes, [0.35, 1.7, 2.45, 0.9, 3.1, 1.25, 2.0]))
    status = dict(zip(sizes, ['ctrl', 'case', 'case', 'ctrl', 'case', 'ctrl', 'case']))
    age = dict(zip(sizes, [41, 57, 63, 38, 70, 45, 52]))
    ctype = rng.choice(np.array(['T cell', 'B cell', 'Mono']), size=n)
    batch = rng.choice(np.array(['b1', 'b2']), size=n)
    sev = np.array([severity[d] for d in donor])
    base = rng.gamma(1.5, 2.0, size=n_genes)
    ct_eff = {c: rng.normal(0, 0.8, size=n_genes) for c in ('T cell', 'B cell', 'Mono')}
    sev_eff = np.zeros(n_genes)
    sev_eff[:25] = rng.normal(0, 0.6, size=25)
    log_mu = (np.log(base)[None, :] + np.stack([ct_eff[c] for c in ctype]) + sev[:, None] * sev_eff[None, :]
              + rng.normal(0, 0.3, size=(n, 1)))
    counts = rng.negative_binomial(2, 2 / (2 + np.exp(log_mu)))
    counts[:, 117] = 0                              # all-zero gene
    totals = counts.sum(axis=1, keepdims=True)
    data = np.log1p(counts / totals * 1e4)
    genes = [f'G{i + 1:03d}' for i in range(n_genes)]
    cells = [f'c{i + 1:04d}' for i in range(n)]
    obs = pd.DataFrame({'donor': donor, 'ctype': ctype, 'batch': batch, 'severity': sev,
                        'status': [status[d] for d in donor], 'age': [age[d] for d in donor],
                        'cellscore': rng.normal(size=n)}, index=cells)
    hvg = [genes[i] for i in rng.permutation(100)[:60]]
    centred = data - data.mean(axis=0)
    u, s, _ = np.linalg.svd(centred, full_matrices=False)
    pca = u[:, :20] * s[:20]
    adata = ad.AnnData(X=sparse.csr_matrix(data), obs=obs, var=pd.DataFrame(index=genes))
    adata.layers['counts'] = sparse.csr_matrix(counts.astype(float))
    adata.obsm['X_pca'] = pca
    big = sparse.random(40, 8000, density=0.3, random_state=7, data_rvs=lambda k: np.random.default_rng(8).exponential(size=k),
                        format='csc')
    return adata, hvg, big


ORACLE_R = r'''
suppressPackageStartupMessages({library(Seurat); library(Matrix)})
d <- commandArgs(TRUE)[1]
wl <- function(x, name) writeLines(as.character(x), file.path(d, name))
wm <- function(m, name) {
  m <- as.matrix(m)
  out <- matrix(sprintf("%.17g", m), nrow = nrow(m))
  dimnames(out) <- dimnames(m)
  if (is.null(rownames(out))) rownames(out) <- seq_len(nrow(out))
  if (is.null(colnames(out))) colnames(out) <- paste0("V", seq_len(ncol(out)))
  write.table(out, file.path(d, name), sep = "\t", quote = FALSE, col.names = NA)
}
mval <- function(v) { a <- array(v$val, dim = dim(v$val)[2:3], dimnames = dimnames(v$val)[2:3]); a }
genes <- readLines(file.path(d, "genes.txt")); cells <- readLines(file.path(d, "cells.txt"))
counts <- as(readMM(file.path(d, "counts.mtx")), "CsparseMatrix")
data <- as(readMM(file.path(d, "data.mtx")), "CsparseMatrix")
dimnames(counts) <- dimnames(data) <- list(genes, cells)
meta <- read.csv(file.path(d, "meta.csv"), row.names = 1, stringsAsFactors = FALSE, check.names = FALSE)
obj <- CreateSeuratObject(counts = counts, meta.data = meta)
obj <- SetAssayData(obj, layer = "data", new.data = data)
hvg <- readLines(file.path(d, "hvg.txt")); VariableFeatures(obj) <- hvg
pca <- as.matrix(read.csv(file.path(d, "pca.csv"), row.names = 1, check.names = FALSE))
colnames(pca) <- paste0("PC_", seq_len(ncol(pca)))
obj[["pca"]] <- CreateDimReducObject(embeddings = pca, key = "PC_", assay = "RNA")

## ---- sketching ----
sk <- function(o, ...) Cells(SketchDataByGroup(o, verbose = FALSE, ...)[["sketch"]])
wl(sk(obj, group.by = "donor", ncells = 40L, method = "Uniform"), "sk_int.txt")
wl(sk(obj, group.by = "donor", ncells = c(D_3 = 55L, D_1 = 30L), method = "Uniform"), "sk_named.txt")
wl(sk(obj, group.by = "donor", ncells = c(20L, 25L, 30L, 35L, 40L, 45L, 50L), method = "Uniform"), "sk_vec.txt")
wl(sk(obj, group.by = "donor", ncells = 1000L, method = "Uniform"), "sk_all.txt")
wl(Cells(SketchData(obj, ncells = 100L, method = "Uniform", verbose = FALSE)[["sketch"]]), "sk_plain.txt")
objs <- obj; objs[["RNA"]] <- split(objs[["RNA"]], f = objs$batch)
wl(Layers(objs[["RNA"]], search = "data"), "split_layers.txt")
wl(sk(objs, group.by = "donor", ncells = 30L, method = "Uniform"), "sk_split.txt")
lst <- list(D_1 = c(data.b1 = 10L, data.b2 = 12L), D_2 = c(data.b1 = 15L, data.b2 = 5L),
            D_3 = c(data.b1 = 20L, data.b2 = 20L), D_4 = c(data.b1 = 8L, data.b2 = 30L),
            D_5 = c(data.b1 = 25L, data.b2 = 9L), D_6 = c(data.b1 = 11L, data.b2 = 13L),
            D_7 = c(data.b1 = 1L, data.b2 = 1L))
wl(sk(objs, group.by = "donor", ncells = lst, method = "Uniform"), "sk_split_list.txt")
wl(Cells(SketchData(objs, ncells = c(data.b1 = 50L, data.b2 = 70L), method = "Uniform", verbose = FALSE)[["sketch"]]),
   "sk_split_plain.txt")
s8 <- SketchData(obj, ncells = 150L, method = "LeverageScore", features = hvg, verbose = FALSE)
wm(data.frame(score = s8$leverage.score), "lev_small.tsv"); wl(Cells(s8[["sketch"]]), "sk_lev.txt")
s10 <- SketchData(obj, ncells = 150L, method = "LeverageScore", features = setdiff(genes, "G118"), verbose = FALSE)
wm(data.frame(score = s10$leverage.score), "lev_lanczos.tsv"); wl(Cells(s10[["sketch"]]), "sk_lev_lanczos.txt")
s9 <- SketchDataByGroup(obj, group.by = "donor", ncells = 40L, method = "LeverageScore", features = hvg, verbose = FALSE)
wl(Cells(s9[["sketch"]]), "sk_lev_group.txt")
big <- as(readMM(file.path(d, "big.mtx")), "CsparseMatrix")
wm(data.frame(score = Seurat:::LeverageScore.default(big, verbose = FALSE)), "lev_big.tsv")

## ---- QuickCorTest ----
wl(QuickCorTest(obj, Y = "severity", group.by = "ctype", min.cells = 100, verbose = FALSE), "q1.txt")
q2 <- QuickCorTest(obj, Y = "status", group.by = "ctype", min.cells = 100, top.prop = 0.05,
                   verbose = FALSE, unlist = FALSE)
for (g in names(q2)) wl(q2[[g]], paste0("q2_", gsub(" ", "", g), ".txt"))
wl(QuickCorTest(obj, Y = "severity", cor.cutoff = 0.1, top.prop = 0.2, min.pct = 0.2, verbose = FALSE), "q3.txt")
wl(QuickCorTest(obj, Y = "ctype", group.by = "batch", cor.cutoff = 0.15, top.prop = NULL, verbose = FALSE), "q4.txt")
wl(QuickCorTest(obj, Y = "severity", group.by = "donor", min.cells = 99, verbose = FALSE), "q5.txt")
cor_ref <- function(yname, cells, min.pct, tag) {
  x <- data[, cells, drop = FALSE]; n <- length(cells)
  Y <- FetchData(obj, vars = yname, clean = FALSE)
  if (is.character(Y[, 1])) Y[, 1] <- as.factor(Y[, 1])
  Y2 <- model.matrix(~. + 0, data = Y[cells, , drop = FALSE])
  Y2 <- Y2[, apply(Y2, 2, function(v) length(unique(v)) > 1), drop = FALSE]
  st <- Seurat:::GroupStats(x, factor(rep("g", n)))
  xy <- Seurat:::GroupCrossprod(x, list(g = Y2), list(g = seq_len(n)))
  keep <- st$nonzero[, 1] >= min.pct * n
  wm(Seurat:::CorFromCrossprod(xy$g[keep, , drop = FALSE], n, st$mean[keep, 1], st$sd[keep, 1], Y2), tag)
}
for (g in unique(meta$ctype)) cor_ref("severity", rownames(meta)[meta$ctype == g], 0.1, paste0("cor1_", gsub(" ", "", g), ".tsv"))
for (g in unique(meta$ctype)) cor_ref("status", rownames(meta)[meta$ctype == g], 0.1, paste0("cor2_", gsub(" ", "", g), ".tsv"))

## ---- ScaleData / RunPLS ----
o2 <- ScaleData(obj, features = hvg, verbose = FALSE)
wm(t(LayerData(o2, layer = "scale.data")), "scale_data.tsv")
pls_dump <- function(o, tag, red = "pls") {
  r <- if (inherits(o, "DimReduc")) o else o[[red]]
  wm(Embeddings(r), paste0(tag, "_scores.tsv")); wm(Loadings(r), paste0(tag, "_proj.tsv"))
  wm(data.frame(stdev = Stdev(r)), paste0(tag, "_stdev.tsv"))
  wm(mval(Misc(r)$R2), paste0(tag, "_r2.tsv")); wm(mval(Misc(r)$RMSEP), paste0(tag, "_rmsep.tsv"))
}
pls_dump(RunPLS(o2, features = hvg, ncomp = 5, Y = "severity", verbose = FALSE), "pls1")
pls_dump(RunPLS(o2, features = hvg, ncomp = 4, Y = "status", verbose = FALSE), "pls2")
pls_dump(RunPLS(o2, features = hvg, ncomp = 6, Y = c("severity", "status"), verbose = FALSE), "pls3")
pls_dump(RunPLS(o2, features = hvg, ncomp = 3, Y = "ctype", verbose = FALSE), "pls4")
dense_x <- as.matrix(LayerData(obj, layer = "data")[hvg, ])           # unscaled, RunPLS.default
pls_dump(RunPLS(dense_x, Y = obj$severity, ncomp = 4, verbose = FALSE), "pls5")
err_sp <- tryCatch({RunPLS(LayerData(obj, layer = "data")[hvg, ], Y = obj$severity, ncomp = 2, verbose = FALSE); "no error"},
                   error = function(e) conditionMessage(e))
writeLines(err_sp, file.path(d, "pls_sparse_err.txt"))

## ---- training sketch, projection, landmarks, NN ----
o5 <- SketchDataByGroup(obj, group.by = "donor", ncells = 50L, method = "Uniform", sketched.assay = "TRAINING", verbose = FALSE)
wl(Cells(o5[["TRAINING"]]), "train.txt")
o5 <- ScaleData(o5, assay = "TRAINING", features = hvg, verbose = FALSE)
o5 <- RunPLS(o5, assay = "TRAINING", features = hvg, ncomp = 5, Y = "severity", verbose = FALSE)
pls_dump(o5, "plst")
proj <- ProjectCellEmbeddings(query = o5, query.assay = "RNA", reference = o5, reference.assay = "TRAINING",
                              reduction = "pls", dims = 1:5, scale = TRUE, normalization.method = "LogNormalize",
                              verbose = FALSE)
wm(proj, "proj.tsv")
o5[["proj.pls"]] <- CreateDimReducObject(embeddings = proj, key = "pPLS_", assay = "RNA")
DefaultAssay(o5) <- "RNA"
o5 <- SketchData(o5, assay = "TRAINING", ncells = 80L, sketched.assay = "LANDMARK", method = "Uniform", verbose = FALSE)
DefaultAssay(o5) <- "RNA"
wl(Cells(o5[["LANDMARK"]]), "landmarks.txt")
o5 <- FindsmNN(o5, sketch.assay = "LANDMARK", reduction = "pca", dims = 1:10, k.nn = 10, nn.method = "rann", verbose = FALSE)
wm(Indices(o5[["single.nn"]]), "smnn_idx.tsv"); wm(Distances(o5[["single.nn"]]), "smnn_dist.tsv")
o5 <- FindsmNN(o5, sketch.assay = "LANDMARK", reduction = "proj.pls", k.nn = 7, l2.norm = FALSE, nn.method = "rann",
               nn.name = "smnn_raw", verbose = FALSE)
wm(Indices(o5[["smnn_raw"]]), "smnn2_idx.tsv"); wm(Distances(o5[["smnn_raw"]]), "smnn2_dist.tsv")

rann_helper <- function(data, query = data, k, method, cache.index = FALSE, ...) {
  res <- RANN::nn2(data = data, query = query, k = k, searchtype = "standard", eps = 0)
  new(Class = "Neighbor", nn.idx = res$nn.idx, nn.dist = res$nn.dists, alg.info = list(),
      cell.names = rownames(x = query))
}
orig_helper <- Seurat:::NNHelper
assignInNamespace("NNHelper", rann_helper, ns = "Seurat")
rl <- list("pca", "proj.pls"); dl <- list(1:10, 1:5)
o5 <- suppressWarnings(FindmmNN(o5, sketch.assay = "LANDMARK", reduction.list = rl, dims.list = dl, k.nn = 5,
                               knn.range = 50, fix.wnn.weights = c(0.5, 0.5), nn.name = "wnn_fixed", verbose = FALSE))
o5 <- suppressWarnings(FindmmNN(o5, sketch.assay = "LANDMARK", reduction.list = rl, dims.list = dl, k.nn = 25,
                               knn.range = 500, fix.wnn.weights = NULL, nn.name = "wnn_calc", verbose = FALSE))
for (nm in c("wnn_fixed", "wnn_calc")) {
  wm(Indices(o5[[nm]]), paste0(nm, "_idx.tsv")); wm(Distances(o5[[nm]]), paste0(nm, "_dist.tsv"))
}
mw <- Seurat:::FindModalityWeights(o5, reduction.list = rl, dims.list = dl, snn.far.nn = FALSE, k.nn = 25, verbose = FALSE)
wm(do.call(cbind, mw@modality.weight.list), "mw_weights.tsv")
wm(do.call(cbind, mw@params$sigma.list), "mw_sigma.tsv")
wm(do.call(cbind, mw@params$nearest.dist), "mw_nearest.tsv")

## ---- GenerateSampleObject ----
dump_g <- function(g, tag) {
  wm(t(as.matrix(LayerData(g, layer = "counts"))), paste0(tag, "_counts.tsv"))
  wm(t(as.matrix(LayerData(g, layer = "data"))), paste0(tag, "_data.tsv"))
  md <- g@meta.data; md$orig.ident <- NULL; md[[grep("^nCount_", colnames(md), value = TRUE)]] <- NULL
  md[[grep("^nFeature_", colnames(md), value = TRUE)]] <- NULL
  write.table(md, file.path(d, paste0(tag, "_meta.tsv")), sep = "\t", quote = FALSE, col.names = NA)
}
dump_g(GenerateSampleObject(o5, nn.name = "wnn_fixed", group.by = "donor", verbose = FALSE), "g1")
use <- readLines(file.path(d, "cells_use.txt"))
dump_g(GenerateSampleObject(o5, nn.name = "wnn_calc", k.nn = 8, group.by = "donor", normalization.method = "LogNormalize",
                            scale.factor = 1000, rename.group.by = "ctype", cells.use = use, verbose = FALSE), "g2")
use2 <- rownames(meta)[meta$donor %in% c("D_1", "D_2")]            # other samples zero-filled
dump_g(GenerateSampleObject(o5, nn.name = "wnn_fixed", group.by = "donor", cells.use = use2, verbose = FALSE), "g4")
raw <- GenerateSampleObject(o5, nn.name = "single.nn", group.by = "donor", rename.group.by = "ctype",
                            return.seurat = FALSE, verbose = FALSE)
wm(raw, "g3_raw.tsv")

## ---- PrepareSampleObject (exact NN via the patched helper) ----
dump_p <- function(p, tag, nn) {
  wl(Cells(p[["TRAINING"]]), paste0(tag, "_train.txt")); wl(Cells(p[["LANDMARK"]]), paste0(tag, "_lm.txt"))
  wl(VariableFeatures(p[["TRAINING"]]), paste0(tag, "_features.txt"))
  wm(Embeddings(p, "proj.pls"), paste0(tag, "_proj.tsv"))
  wm(Indices(p[[nn]]), paste0(tag, "_idx.tsv")); wm(Distances(p[[nn]]), paste0(tag, "_dist.tsv"))
}
p_args <- list(object = obj, Y = "severity", group.by.Sketch = "donor", ncells.per.group = 50, ncells.landmark = 80,
               ncomp = 5, k.nn = 5, knn.range = 60, dims.reduction.1 = 1:10, verbose = FALSE)
dump_p(suppressWarnings(suppressMessages(do.call(PrepareSampleObject, p_args))), "p1", "weighted.nn")
dump_p(suppressWarnings(suppressMessages(do.call(PrepareSampleObject, modifyList(p_args, list(modality = "single"))))), "p2", "single.nn")
dump_p(suppressWarnings(suppressMessages(do.call(PrepareSampleObject, modifyList(p_args, list(landmark.sketch.method = "Uniform",
       k.nn = 22)) |> c(list(fix.wnn.weights = NULL))))), "p3", "weighted.nn")
assignInNamespace("NNHelper", orig_helper, ns = "Seurat")

## ---- unpatched Annoy (approximate) for the boundary statistic ----
o5 <- suppressWarnings(FindmmNN(o5, sketch.assay = "LANDMARK", reduction.list = rl, dims.list = dl, k.nn = 5,
                               knn.range = 50, fix.wnn.weights = c(0.5, 0.5), nn.name = "wnn_annoy", verbose = FALSE))
wm(Indices(o5[["wnn_annoy"]]), "wnn_annoy_idx.tsv")
'''


@pytest.fixture(scope='module')
def oracle(tmp_path_factory):
    d = tmp_path_factory.mktemp('s6b2')
    adata, hvg, big = _make_data()
    spio.mmwrite(str(d / 'counts.mtx'), sparse.csc_matrix(adata.layers['counts'].T), precision=17)
    spio.mmwrite(str(d / 'data.mtx'), sparse.csc_matrix(adata.X.T), precision=17)
    spio.mmwrite(str(d / 'big.mtx'), big, precision=17)
    (d / 'genes.txt').write_text('\n'.join(adata.var_names) + '\n')
    (d / 'cells.txt').write_text('\n'.join(adata.obs_names) + '\n')
    (d / 'hvg.txt').write_text('\n'.join(hvg) + '\n')
    adata.obs.to_csv(d / 'meta.csv', float_format='%.17g')
    pd.DataFrame(adata.obsm['X_pca'], index=adata.obs_names).to_csv(d / 'pca.csv', float_format='%.17g')
    use = adata.obs_names[np.random.default_rng(3).random(adata.n_obs) < 0.7]
    (d / 'cells_use.txt').write_text('\n'.join(use) + '\n')
    script = d / 'oracle.R'
    script.write_text(ORACLE_R)
    res = subprocess.run([RSCRIPT, '--vanilla', str(script), str(d)], capture_output=True, text=True,
                         timeout=3000, env=_env())
    assert res.returncode == 0, res.stderr[-4000:]
    return {'dir': d, 'adata': adata, 'hvg': hvg, 'big': big, 'cells_use': list(use)}


def _lines(o, name):
    return [x for x in (o['dir'] / name).read_text().splitlines() if x]


def _tsv(o, name):
    return pd.read_csv(o['dir'] / name, sep='\t', index_col=0)


# ---------------------------------------------------------------------------
# SketchDataByGroup / SketchData
# ---------------------------------------------------------------------------
def test_sketch_uniform_matches_r_exactly(oracle):
    a = oracle['adata']
    cases = [('sk_int.txt', dict(groupby='donor', n_cells=40)),
             ('sk_named.txt', dict(groupby='donor', n_cells={'D_3': 55, 'D_1': 30})),
             ('sk_vec.txt', dict(groupby='donor', n_cells=[20, 25, 30, 35, 40, 45, 50])),
             ('sk_all.txt', dict(groupby='donor', n_cells=1000)),
             ('sk_plain.txt', dict(groupby=None, n_cells=100)),
             ('sk_split.txt', dict(groupby='donor', n_cells=30, layer_column='batch')),
             ('sk_split_list.txt', dict(groupby='donor', layer_column='batch', n_cells={
                 'D_1': {'b1': 10, 'b2': 12}, 'D_2': {'b1': 15, 'b2': 5}, 'D_3': {'b1': 20, 'b2': 20},
                 'D_4': {'b1': 8, 'b2': 30}, 'D_5': {'b1': 25, 'b2': 9}, 'D_6': {'b1': 11, 'b2': 13},
                 'D_7': {'b1': 1, 'b2': 1}})),
             ('sk_split_plain.txt', dict(groupby=None, layer_column='batch', n_cells={'b1': 50, 'b2': 70}))]
    # split() orders layers by first appearance (here b2 first), not alphabetically
    assert _lines(oracle, 'split_layers.txt') == ['data.' + b for b in dict.fromkeys(a.obs['batch'])]
    for name, kw in cases:
        out = ssd.sketch_data_by_group(a, source='X', method='Uniform', **kw)
        assert list(out['cells']) == _lines(oracle, name), name
    # discriminating power: a plain sample.int draw (no prob walk) or a seed
    # without the group/layer offsets picks different cells
    pos = np.flatnonzero(a.obs['donor'].to_numpy() == 'D_1')
    from sctidy._r.random import _r_sample
    naive = sorted(a.obs_names[pos[_r_sample(len(pos), 40, 124)]])
    r_d1 = [c for c in _lines(oracle, 'sk_int.txt') if a.obs.loc[c, 'donor'] == 'D_1']
    assert naive != sorted(r_d1)
    wrong_seed = sorted(a.obs_names[pos[_sample_prob(_RUnif(123), np.ones(len(pos)), 40)]])
    assert wrong_seed != sorted(r_d1)


def test_leverage_score_small_path_vs_irlba(oracle):
    a = oracle['adata']
    ref = _tsv(oracle, 'lev_small.tsv')['score'].to_numpy()
    out = ssd.sketch_data(a, source='X', n_cells=150, method='LeverageScore', features=oracle['hvg'])
    _report('leverage small path (exact SVD vs irlba)', out['leverage_score'].to_numpy(), ref)
    np.testing.assert_allclose(out['leverage_score'].to_numpy(), ref, rtol=1e-5)
    # selection given R's own scores is exact; with Python scores it matches here too
    sel = a.obs_names[np.sort(_sample_prob(_RUnif(123), ref, 150))]
    assert list(sel) == _lines(oracle, 'sk_lev.txt')
    assert list(out['cells']) == _lines(oracle, 'sk_lev.txt')
    # nv = 50 of 119 features: irlba runs its Lanczos iteration (no full-SVD warning)
    feats = [g for g in a.var_names if g != 'G118']
    ref2 = _tsv(oracle, 'lev_lanczos.tsv')['score'].to_numpy()
    out2 = ssd.sketch_data(a, source='X', n_cells=150, method='LeverageScore', features=feats)
    _report('leverage small path, Lanczos regime (exact SVD vs irlba)', out2['leverage_score'].to_numpy(), ref2)
    np.testing.assert_allclose(out2['leverage_score'].to_numpy(), ref2, rtol=1e-5)
    assert list(out2['cells']) == _lines(oracle, 'sk_lev_lanczos.txt')
    grp = ssd.sketch_data_by_group(a, source='X', groupby='donor', n_cells=40, method='LeverageScore',
                                   features=oracle['hvg'])
    assert list(grp['cells']) == _lines(oracle, 'sk_lev_group.txt')


def test_leverage_score_large_path_matches_r(oracle):
    big = oracle['big'].toarray()
    ref = _tsv(oracle, 'lev_big.tsv')['score'].to_numpy()
    out = _leverage_score(big, None, 123)
    _report('leverage large path (CountSketch+QR+JL)', out, ref)
    np.testing.assert_allclose(out, ref, rtol=1e-9)
    # a QR with flipped row signs (a plausible wrong convention) changes the JL scores
    q_wrong = _leverage_score(big[::-1].copy(), None, 123)
    assert not np.allclose(q_wrong, ref, rtol=1e-3)


# ---------------------------------------------------------------------------
# QuickCorTest
# ---------------------------------------------------------------------------
def test_quick_cor_test_gene_lists_and_correlations(oracle):
    a = oracle['adata']
    q1 = ssd.quick_cor_test(a, source='X', response='severity', groupby='ctype')
    assert q1['features'] == _lines(oracle, 'q1.txt')
    for g, frame in q1['correlations'].items():
        ref = _tsv(oracle, f'cor1_{g.replace(" ", "")}.tsv')
        assert list(frame.columns) == list(ref.columns) and frame.shape == ref.shape   # R rows unnamed
        _report(f'QuickCorTest cor severity/{g}', frame.to_numpy(), ref.to_numpy())
        np.testing.assert_allclose(frame.to_numpy(), ref.to_numpy(), rtol=1e-10, atol=1e-13)
    q2 = ssd.quick_cor_test(a, source='X', response='status', groupby='ctype', top_prop=0.05)
    for g, genes in q2['features_by_group'].items():
        assert genes == _lines(oracle, f'q2_{g.replace(" ", "")}.txt'), g
        ref = _tsv(oracle, f'cor2_{g.replace(" ", "")}.tsv')
        np.testing.assert_allclose(q2['correlations'][g].to_numpy(), ref.to_numpy(), rtol=1e-10, atol=1e-13)
    q3 = ssd.quick_cor_test(a, source='X', response='severity', cor_cutoff=0.1, top_prop=0.2, min_pct=0.2)
    assert q3['features'] == _lines(oracle, 'q3.txt')
    q4 = ssd.quick_cor_test(a, source='X', response='ctype', groupby='batch', cor_cutoff=0.15, top_prop=None)
    assert q4['features'] == _lines(oracle, 'q4.txt')
    q5 = ssd.quick_cor_test(a, source='X', response='severity', groupby='donor', min_cells=99)
    assert q5['features'] == _lines(oracle, 'q5.txt')
    assert q5['features_by_group']['D_5'] is None          # 98 cells < 99


# ---------------------------------------------------------------------------
# ScaleData / RunPLS / ProjectCellEmbeddings
# ---------------------------------------------------------------------------
def _scaled(a, hvg, cells=None):
    rows = slice(None) if cells is None else a.obs_names.get_indexer(cells)
    x = a.X[rows][:, a.var_names.get_indexer(hvg)]
    obs = a.obs.iloc[rows] if cells is not None else a.obs
    return ad.AnnData(X=_scale_rows(x), obs=obs.copy(), var=pd.DataFrame(index=hvg))


def _align_signs(ours, ref):
    s = np.sign((ours * ref).sum(axis=0))
    s[s == 0] = 1
    return s


@pytest.mark.parametrize('tag,response,ncomp,multi', [
    ('pls1', 'severity', 5, False), ('pls2', 'status', 4, True),
    ('pls3', ['severity', 'status'], 6, True), ('pls4', 'ctype', 3, True), ('pls5', 'severity', 4, False)])
def test_run_pls_matches_r(oracle, tag, response, ncomp, multi):
    a, hvg = oracle['adata'], oracle['hvg']
    sc = _scaled(a, hvg)
    if tag == 'pls5':                                          # RunPLS.default on unscaled data
        sc = ad.AnnData(X=a.X[:, a.var_names.get_indexer(hvg)].toarray(), obs=a.obs.copy(),
                        var=pd.DataFrame(index=hvg))
    if tag == 'pls1':
        ref_scale = _tsv(oracle, 'scale_data.tsv')[hvg]
        _report('ScaleData', sc.X, ref_scale.to_numpy())
        np.testing.assert_allclose(sc.X, ref_scale.to_numpy(), rtol=1e-10, atol=1e-12)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)          # zero-variance G118 is dropped, as in R
        out = ssd.run_pls(sc, source='X', response=response, features=hvg, n_comps=ncomp)
    scores, proj = _tsv(oracle, f'{tag}_scores.tsv'), _tsv(oracle, f'{tag}_proj.tsv')
    assert list(out['projection'].index) == list(proj.index)
    s = _align_signs(out['scores'].to_numpy(), scores.to_numpy())
    if not multi:
        assert (s == 1).all()                                  # single response: R's signs exactly
    _report(f'RunPLS {tag} scores', out['scores'].to_numpy() * s, scores.to_numpy())
    np.testing.assert_allclose(out['scores'].to_numpy() * s, scores.to_numpy(), rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(out['projection'].to_numpy() * s, proj.to_numpy(), rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(out['stdev'], _tsv(oracle, f'{tag}_stdev.tsv')['stdev'].to_numpy(), rtol=1e-8)
    r2, rmsep = _tsv(oracle, f'{tag}_r2.tsv'), _tsv(oracle, f'{tag}_rmsep.tsv')
    assert list(out['R2'].columns) == list(r2.columns)
    if tag in ('pls1', 'pls5'):
        # naming deviation: pls labels a one-column response by the formula variable 'Y_mat'
        assert list(r2.index) == ['Y_mat'] and list(out['R2'].index) == ['severity']
    else:
        assert list(out['R2'].index) == list(r2.index)
    _report(f'RunPLS {tag} R2', out['R2'].to_numpy(), r2.to_numpy())
    np.testing.assert_allclose(out['R2'].to_numpy(), r2.to_numpy(), rtol=1e-8, atol=1e-12)
    np.testing.assert_allclose(out['RMSEP'].to_numpy(), rmsep.to_numpy(), rtol=1e-8)
    if tag == 'pls5':
        # discriminating power: sklearn's NIPALS PLSRegression with its default
        # scale=True (unit-variance X and Y) is a different model on unscaled data;
        # scale=False agrees up to sign (single response), so scaling is the gap.
        from sklearn.cross_decomposition import PLSRegression
        y = a.obs[['severity']].to_numpy()
        ref = scores.to_numpy()
        sk = PLSRegression(n_components=ncomp).fit(sc.X, y)
        assert not np.allclose(np.abs(sk.x_scores_), np.abs(ref), rtol=1e-3)
        sk0 = PLSRegression(n_components=ncomp, scale=False).fit(sc.X, y)
        np.testing.assert_allclose(np.abs(sk0.x_scores_), np.abs(ref), rtol=1e-6, atol=1e-8)


def test_project_cell_embeddings_matches_r(oracle):
    a, hvg = oracle['adata'], oracle['hvg']
    train = _lines(oracle, 'train.txt')
    sk = ssd.sketch_data_by_group(a, source='X', groupby='donor', n_cells=50)
    assert list(sk['cells']) == train
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        pls = ssd.run_pls(_scaled(a, hvg, train), source='X', response='severity', features=hvg, n_comps=5)
    np.testing.assert_allclose(pls['scores'].to_numpy(), _tsv(oracle, 'plst_scores.tsv').to_numpy(), rtol=1e-8,
                               atol=1e-10)
    proj = ssd.project_cell_embeddings(a, a[train], query_source='X', reference_source='X',
                                       loadings=pls['projection'])
    ref = _tsv(oracle, 'proj.tsv')
    _report('ProjectCellEmbeddings', proj.to_numpy(), ref.to_numpy())
    np.testing.assert_allclose(proj.to_numpy(), ref.loc[proj.index].to_numpy(), rtol=1e-8, atol=1e-10)


# ---------------------------------------------------------------------------
# FindsmNN / FindmmNN
# ---------------------------------------------------------------------------
def _nn_obj(oracle):
    a = oracle['adata'].copy()
    proj = _tsv(oracle, 'proj.tsv').loc[a.obs_names]
    a.obsm['proj_pls'] = proj.to_numpy()
    return a


def test_find_sm_nn_matches_rann(oracle):
    a = _nn_obj(oracle)
    lm = _lines(oracle, 'landmarks.txt')
    train = a[_lines(oracle, 'train.txt')]
    assert list(ssd.sketch_data(train, source='X', n_cells=80, method='Uniform')['cells']) == lm
    out = ssd.find_sm_nn(a, reduction='pca', landmarks=lm, dims=range(10), k_nn=10)
    idx, dist = _tsv(oracle, 'smnn_idx.tsv').to_numpy() - 1, _tsv(oracle, 'smnn_dist.tsv').to_numpy()
    assert (out['indices'] == idx).all()
    _report('FindsmNN distances', out['distances'], dist)
    np.testing.assert_allclose(out['distances'], dist, rtol=1e-10, atol=1e-12)
    out2 = ssd.find_sm_nn(a, reduction='proj_pls', landmarks=lm, k_nn=7, l2_norm=False)
    assert (out2['indices'] == _tsv(oracle, 'smnn2_idx.tsv').to_numpy() - 1).all()
    np.testing.assert_allclose(out2['distances'], _tsv(oracle, 'smnn2_dist.tsv').to_numpy(), rtol=1e-10)


def test_find_mm_nn_fixed_and_computed_weights(oracle):
    a = _nn_obj(oracle)
    lm = _lines(oracle, 'landmarks.txt')
    kw = dict(reductions=['pca', 'proj_pls'], landmarks=lm, dims=[list(range(10)), None])
    fixed = ssd.find_mm_nn(a, k_nn=5, knn_range=50, fix_wnn_weights=[0.5, 0.5], **kw)
    idx = _tsv(oracle, 'wnn_fixed_idx.tsv').to_numpy() - 1
    assert fixed['indices'].shape == (a.n_obs, 20)
    match = (fixed['indices'] == idx).mean()
    print(f'ORACLE FindmmNN fixed index agreement={match:.6f}')
    assert match == 1.0
    _check_wnn_dist('FindmmNN fixed weights', fixed['distances'], _tsv(oracle, 'wnn_fixed_dist.tsv').to_numpy())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)           # knn_range capped at 80 landmarks
        calc = ssd.find_mm_nn(a, k_nn=25, knn_range=500, **kw)
    for name, ref in (('weights', 'mw_weights.tsv'), ('sigma', 'mw_sigma.tsv'), ('nearest_dist', 'mw_nearest.tsv')):
        r = _tsv(oracle, ref).to_numpy()
        _report(f'FindModalityWeights {name}', calc[name].to_numpy(), r)
        np.testing.assert_allclose(calc[name].to_numpy(), r, rtol=1e-9, atol=1e-12)
    idx = _tsv(oracle, 'wnn_calc_idx.tsv').to_numpy() - 1
    match = (calc['indices'] == idx).mean()
    print(f'ORACLE FindmmNN computed-weight index agreement={match:.6f}')
    assert match == 1.0
    _check_wnn_dist('FindmmNN computed weights', calc['distances'], _tsv(oracle, 'wnn_calc_dist.tsv').to_numpy())
    # Annoy boundary: unpatched R (approximate) vs exact Python neighbour sets
    annoy = _tsv(oracle, 'wnn_annoy_idx.tsv').to_numpy() - 1
    overlap = np.mean([len(set(x) & set(y)) / len(x) for x, y in zip(fixed['indices'], annoy)])
    print(f'ORACLE FindmmNN exact vs R annoy neighbour-set overlap={overlap:.4f}')
    assert overlap > 0.9


# ---------------------------------------------------------------------------
# GenerateSampleObject
# ---------------------------------------------------------------------------
def _nn_from_r(oracle, prefix, a):
    return {'indices': _tsv(oracle, f'{prefix}_idx.tsv').to_numpy().astype(np.int64) - 1,
            'cells': a.obs_names, 'landmarks': pd.Index(_lines(oracle, 'landmarks.txt'))}


def test_generate_sample_object_matches_r(oracle):
    a = _nn_obj(oracle)
    g1 = ssd.generate_sample_object(a, neighbors=_nn_from_r(oracle, 'wnn_fixed', a), groupby='donor')
    counts, data = _tsv(oracle, 'g1_counts.tsv'), _tsv(oracle, 'g1_data.tsv')
    assert list(g1.obs_names) == list(counts.index) == ['D-1', 'D-2', 'D-3', 'D-4', 'D-5', 'D-6', 'D-7']
    assert [v.replace('_', '-') for v in g1.var_names] == list(counts.columns)
    np.testing.assert_array_equal(g1.layers['counts'], counts.to_numpy())
    _report('GenerateSampleObject ChiSquared', g1.X, data.to_numpy())
    np.testing.assert_allclose(g1.X, data.to_numpy(), rtol=1e-12, atol=1e-13)
    meta = pd.read_csv(oracle['dir'] / 'g1_meta.tsv', sep='\t', index_col=0)
    # R also carries the leverage.score columns SketchData wrote into its meta.data
    # (constant 1 for Uniform); the Python sketch never writes to obs.
    assert [c for c in meta.columns if c.startswith('leverage.score')] == ['leverage.score', 'leverage.score.1']
    meta = meta.drop(columns=['leverage.score', 'leverage.score.1'])
    assert list(g1.obs.columns) == list(meta.columns) == ['donor', 'severity', 'status', 'age']
    pd.testing.assert_frame_equal(g1.obs.reset_index(drop=True), meta.reset_index(drop=True), check_dtype=False)
    # discriminating power: keeping landmark columns changes the counts
    nn = _nn_from_r(oracle, 'wnn_fixed', a)
    wrong = np.zeros_like(g1.layers['counts'])
    lab = {s: i for i, s in enumerate(['D_1', 'D_2', 'D_3', 'D_4', 'D_5', 'D_6', 'D_7'])}
    for c, row in enumerate(nn['indices'][:, :5]):
        np.add.at(wrong[lab[a.obs['donor'].iloc[c]]], row, 1)
    assert not np.array_equal(wrong, counts.to_numpy())
    g2 = ssd.generate_sample_object(a, neighbors=_nn_from_r(oracle, 'wnn_calc', a), groupby='donor', k_nn=8,
                                    normalization_method='LogNormalize', scale_factor=1000, rename_column='ctype',
                                    cells=oracle['cells_use'])
    c2, d2 = _tsv(oracle, 'g2_counts.tsv'), _tsv(oracle, 'g2_data.tsv')
    assert [v.replace('_', '-') for v in g2.var_names] == list(c2.columns)
    np.testing.assert_array_equal(g2.layers['counts'], c2.to_numpy())
    _report('GenerateSampleObject LogNormalize', g2.X, d2.to_numpy())
    np.testing.assert_allclose(g2.X, d2.to_numpy(), rtol=1e-12, atol=1e-14)
    use2 = list(a.obs_names[a.obs['donor'].isin(['D_1', 'D_2'])])
    g4 = ssd.generate_sample_object(a, neighbors=_nn_from_r(oracle, 'wnn_fixed', a), groupby='donor', cells=use2)
    c4, d4 = _tsv(oracle, 'g4_counts.tsv'), _tsv(oracle, 'g4_data.tsv')
    assert list(g4.obs_names) == list(c4.index) and c4.iloc[2:].to_numpy().sum() == 0
    np.testing.assert_array_equal(g4.layers['counts'], c4.to_numpy())
    _report('GenerateSampleObject zero-filled samples', g4.X, d4.to_numpy())
    np.testing.assert_allclose(g4.X, d4.to_numpy(), rtol=1e-12, atol=1e-13)
    raw = _tsv(oracle, 'g3_raw.tsv')
    sm = {'indices': _tsv(oracle, 'smnn_idx.tsv').to_numpy().astype(np.int64) - 1, 'cells': a.obs_names,
          'landmarks': pd.Index(_lines(oracle, 'landmarks.txt'))}
    g3 = ssd.generate_sample_object(a, neighbors=sm, groupby='donor', rename_column='ctype')
    assert list(g3.var_names) == list(raw.index)                # '<label>_LM<i>', whitespace -> '_'
    np.testing.assert_array_equal(g3.layers['counts'].T, raw.to_numpy())


# ---------------------------------------------------------------------------
# PrepareSampleObject end to end
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('tag,kw', [
    ('p1', {}), ('p2', {'modality': 'single'}),
    ('p3', {'landmark_sketch_method': 'Uniform', 'fix_wnn_weights': None, 'k_nn': 22})])
def test_prepare_sample_object_end_to_end(oracle, tag, kw):
    a = oracle['adata']
    args = dict(source='X', response='severity', variable_features=oracle['hvg'], groupby_sketch='donor',
                n_cells_per_group=50, n_cells_landmark=80, n_comps=5, k_nn=5, knn_range=60, n_dims=10)
    args.update(kw)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        out = ssd.prepare_sample_object(a, **args)
    assert list(out['training_cells']) == _lines(oracle, f'{tag}_train.txt')
    assert out['features'] == [f for f in _lines(oracle, f'{tag}_features.txt') if f != 'G118']
    assert list(out['landmarks']) == _lines(oracle, f'{tag}_lm.txt')
    ref = _tsv(oracle, f'{tag}_proj.tsv').loc[a.obs_names]
    s = _align_signs(out['embedding'].to_numpy(), ref.to_numpy())
    assert (s == 1).all()
    _report(f'PrepareSampleObject {tag} projection', out['embedding'].to_numpy(), ref.to_numpy())
    np.testing.assert_allclose(out['embedding'].to_numpy(), ref.to_numpy(), rtol=1e-8, atol=1e-10)
    idx = _tsv(oracle, f'{tag}_idx.tsv').to_numpy() - 1
    agree = (out['neighbors']['indices'] == idx).mean()
    print(f'ORACLE PrepareSampleObject {tag} index agreement={agree:.6f}')
    assert agree == 1.0
    ref_dist = _tsv(oracle, f'{tag}_dist.tsv').to_numpy()
    if tag == 'p2':
        np.testing.assert_allclose(out['neighbors']['distances'], ref_dist, rtol=1e-8, atol=1e-10)
    else:
        _check_wnn_dist(f'PrepareSampleObject {tag}', out['neighbors']['distances'], ref_dist)
