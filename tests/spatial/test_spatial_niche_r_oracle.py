"""R oracles for the Seurat 6.0.1 ``BuildNicheAssay`` port and R ``kmeans``.

One module-scoped run of unmodified R 4.6.2 ``stats::kmeans`` (Hartigan-Wong)
and Seurat 6.0.1 ``BuildNicheAssay`` in the reference R environment
(``_paths.RSCRIPT``) on fixed-seed synthetic data written by Python as raw
little-endian doubles. Compared exactly: k-means clusters, sizes, iterations,
``ifault``, niche neighbour counts, Seurat ``ScaleData`` values and niche
labels; k-means centres / within-cluster sums of squares to ``rtol=1e-10``.
For the exact oracle the R script swaps Seurat's internal ``NNHelper`` for an
exact RANN kd-tree search (test-only ``assignInNamespace``; Seurat's default
Annoy index is approximate); the unpatched Annoy run is also compared and must
agree on these well-separated random coordinates. Measured errors are printed as
``ORACLE`` lines (``pytest -s``). R is a test oracle only. Skipped when the
Rscript is unavailable.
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
from scipy import sparse

from sctidy._r.kmeans import r_kmeans
from sctidy.spatial.niche import build_niche_assay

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
        out = subprocess.run([RSCRIPT, '--vanilla', '-e',
                              'cat(as.character(packageVersion("Seurat")))'],
                             capture_output=True, text=True, timeout=300, env=_env())
        return int(out.stdout.strip().split('.')[0])
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


pytestmark = pytest.mark.skipif((_seurat_major() or 0) < 6,
                                reason='reference Rscript with Seurat >= 6 unavailable')


def _report(name, ours, ref):
    ours = np.asarray(ours, dtype=float).ravel()
    ref = np.asarray(ref, dtype=float).ravel()
    abs_err = float(np.max(np.abs(ours - ref))) if ours.size else 0.0
    nz = ref != 0
    rel = float(np.max(np.abs(ours - ref)[nz] / np.abs(ref[nz]))) if nz.any() else 0.0
    print(f'ORACLE {name}: n={ours.size} max_abs={abs_err:.3e} max_rel={rel:.3e}')


KMEANS_CASES = {   # name: (matrix name, k, nstart, iter_max, seed)
    'blobs_n1': ('blobs', 4, 1, 10, 11),
    'blobs_n10': ('blobs', 4, 10, 10, 3),
    'blobs_k2': ('blobs', 2, 5, 10, 7),
    'grid_dup': ('grid', 5, 8, 10, 2),
    'grid_n1_dup': ('grid', 3, 1, 10, 9),
    'blobs_iter1': ('blobs', 6, 3, 1, 4),
    'noise_k8': ('noise', 8, 30, 10, 1),
}
NICHE_CASES = {    # name: (coords, labels, n_neighbors, n_niches, seed)
    'default': ('tissue', 'ct', 20, 4, 1),
    'k10_n6': ('tissue', 'ct', 10, 6, 42),
    'factor': ('tissue', 'ct_f', 15, 3, 7),
    'small': ('small', 'ct_small', 20, 2, 5),
}


def _matrices():
    rng = np.random.default_rng(29)
    centres = rng.normal(0, 4, size=(5, 3))
    blobs = np.concatenate([c + rng.normal(0, 1, size=(40, 3)) for c in centres])
    grid = rng.integers(0, 4, size=(150, 2)).astype(float)           # many duplicate rows
    noise = rng.normal(size=(300, 5))
    return {'blobs': blobs, 'grid': grid, 'noise': noise}


def _tissue():
    rng = np.random.default_rng(1129)
    n = 400
    coords = rng.uniform(0, 100, size=(n, 2))
    zone = (coords[:, 0] > 50).astype(int) + 2 * (coords[:, 1] > 50).astype(int)
    probs = np.array([[.6, .2, .1, .1, 0], [.1, .6, .2, .05, .05], [.1, .1, .6, .1, .1],
                      [.05, .05, .1, .2, .6]])
    ct = np.array([rng.choice(list('ABCDE'), p=probs[z]) for z in zone])
    small = rng.uniform(0, 10, size=(15, 2))
    ct_small = rng.choice(list('xyz'), size=15)
    cells = [f'cell{i + 1:04d}' for i in range(n)]
    a = ad.AnnData(X=sparse.csr_matrix((n, 3)), obs=pd.DataFrame(
        {'ct': ct, 'ct_f': pd.Categorical(ct, categories=['E', 'Q', 'C', 'A', 'B', 'D'])},
        index=cells))
    a.obsm['spatial'] = coords
    s = ad.AnnData(X=sparse.csr_matrix((15, 3)),
                   obs=pd.DataFrame({'ct_small': ct_small}, index=[f's{i + 1:02d}' for i in range(15)]))
    s.obsm['spatial'] = small
    return {'tissue': a, 'small': s}


ORACLE_R = r'''
suppressPackageStartupMessages({library(Seurat); library(Matrix)})
d <- commandArgs(TRUE)[1]
rb <- function(name, nr, nc) matrix(readBin(file.path(d, name), "double", n = nr * nc, size = 8,
                                            endian = "little"), nr, nc)
wv <- function(x, name) writeLines(sprintf("%.17g", as.numeric(x)), file.path(d, name))
wi <- function(x, name) writeLines(as.character(x), file.path(d, name))
cap <- function(expr) {
  w <- character(0)
  v <- withCallingHandlers(expr, warning = function(x) { w <<- c(w, conditionMessage(x)); invokeRestart("muffleWarning") })
  list(value = v, warnings = w)
}
## ---- kmeans ----
km <- read.delim(file.path(d, "kmeans_cases.tsv"), stringsAsFactors = FALSE)
for (r in seq_len(nrow(km))) {
  cs <- km[r, ]
  x <- rb(paste0(cs$matrix, ".bin"), cs$nrow, cs$ncol)
  set.seed(cs$seed)
  res <- cap(kmeans(x, centers = cs$k, nstart = cs$nstart, iter.max = cs$iter_max))
  f <- res$value; tag <- cs$name
  wi(f$cluster, paste0("km_", tag, "_cluster.txt")); wv(f$centers, paste0("km_", tag, "_centers.txt"))
  wv(f$withinss, paste0("km_", tag, "_withinss.txt")); wi(f$size, paste0("km_", tag, "_size.txt"))
  wv(c(f$tot.withinss, f$totss, f$betweenss), paste0("km_", tag, "_tot.txt"))
  wi(c(f$iter, f$ifault), paste0("km_", tag, "_iter.txt"))
  writeLines(res$warnings, file.path(d, paste0("km_", tag, "_warn.txt")))
}
## ---- BuildNicheAssay ----
rann_helper <- function(data, query = data, k, method, cache.index = FALSE, ...) {
  res <- RANN::nn2(data = data, query = query, k = k, searchtype = "standard", eps = 0)
  new(Class = "Neighbor", nn.idx = res$nn.idx, nn.dist = res$nn.dists, alg.info = list(),
      cell.names = rownames(x = query))
}
orig_helper <- Seurat:::NNHelper
nc <- read.delim(file.path(d, "niche_cases.tsv"), stringsAsFactors = FALSE)
run_niche <- function(cs, tag) {
  cells <- readLines(file.path(d, paste0(cs$coords, "_cells.txt")))
  n <- length(cells)
  xy <- rb(paste0(cs$coords, "_xy.bin"), n, 2)
  lab <- readLines(file.path(d, paste0(cs$coords, "_", cs$labels, ".txt")))
  counts <- Matrix(0, 3, n, sparse = TRUE, dimnames = list(paste0("g", 1:3), cells))
  obj <- suppressWarnings(CreateSeuratObject(counts = counts))
  obj$lab <- if (cs$labels == "ct_f") factor(lab, levels = c("E", "Q", "C", "A", "B", "D")) else lab
  cents <- CreateCentroids(data.frame(x = xy[, 1], y = xy[, 2], cell = cells))
  obj[["fov1"]] <- CreateFOV(coords = list(centroids = cents), type = "centroids", assay = "RNA")
  set.seed(cs$seed)
  res <- cap(BuildNicheAssay(obj, fov = "fov1", group.by = "lab", neighbors.k = cs$k,
                             niches.k = cs$niches))
  o <- res$value
  wi(Cells(o[["fov1"]]), paste0("nb_", tag, "_cells.txt"))
  wi(rownames(o[["niche"]]), paste0("nb_", tag, "_groups.txt"))
  wv(t(as.matrix(LayerData(o[["niche"]], layer = "counts"))), paste0("nb_", tag, "_counts.txt"))
  wv(t(o[["niche"]]@scale.data), paste0("nb_", tag, "_scaled.txt"))
  wi(as.integer(o$niches[Cells(o[["fov1"]])]), paste0("nb_", tag, "_niches.txt"))
  writeLines(res$warnings, file.path(d, paste0("nb_", tag, "_warn.txt")))
}
assignInNamespace("NNHelper", rann_helper, ns = "Seurat")
for (r in seq_len(nrow(nc))) run_niche(nc[r, ], paste0(nc$name[r], "_exact"))
assignInNamespace("NNHelper", orig_helper, ns = "Seurat")
for (r in seq_len(nrow(nc))) run_niche(nc[r, ], paste0(nc$name[r], "_annoy"))
'''


@pytest.fixture(scope='module')
def oracle(tmp_path_factory):
    d = tmp_path_factory.mktemp('niche_kmeans')
    mats = _matrices()
    for name, x in mats.items():
        np.asfortranarray(x).T.astype('<f8').tofile(d / f'{name}.bin')      # column-major
    pd.DataFrame([dict(name=k, matrix=m, nrow=mats[m].shape[0], ncol=mats[m].shape[1], k=kk,
                       nstart=ns, iter_max=it, seed=sd)
                  for k, (m, kk, ns, it, sd) in KMEANS_CASES.items()]).to_csv(
        d / 'kmeans_cases.tsv', sep='\t', index=False)
    tissues = _tissue()
    for name, a in tissues.items():
        (d / f'{name}_cells.txt').write_text('\n'.join(a.obs_names) + '\n')
        np.asfortranarray(a.obsm['spatial']).T.astype('<f8').tofile(d / f'{name}_xy.bin')
        for col in a.obs.columns:
            (d / f'{name}_{col}.txt').write_text('\n'.join(a.obs[col].astype(str)) + '\n')
    pd.DataFrame([dict(name=k, coords=c, labels=lab, k=kk, niches=nn, seed=sd)
                  for k, (c, lab, kk, nn, sd) in NICHE_CASES.items()]).to_csv(
        d / 'niche_cases.tsv', sep='\t', index=False)
    script = d / 'oracle.R'
    script.write_text(ORACLE_R)
    proc = subprocess.run([RSCRIPT, '--vanilla', str(script), str(d)], capture_output=True,
                          text=True, timeout=1800, env=_env())
    assert proc.returncode == 0, proc.stderr[-4000:]
    return d, mats, tissues


def _nums(path):
    return np.array([float(v) for v in path.read_text().split()])


@pytest.mark.parametrize('tag', list(KMEANS_CASES))
def test_r_kmeans_matches_stats_kmeans(oracle, tag):
    d, mats, _ = oracle
    matrix, k, nstart, iter_max, seed = KMEANS_CASES[tag]
    x = mats[matrix]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        fit = r_kmeans(x, k, nstart=nstart, iter_max=iter_max, seed=seed)
    np.testing.assert_array_equal(fit['cluster'], _nums(d / f'km_{tag}_cluster.txt'))
    np.testing.assert_array_equal(fit['size'], _nums(d / f'km_{tag}_size.txt'))
    np.testing.assert_array_equal([fit['iter'], fit['ifault']], _nums(d / f'km_{tag}_iter.txt'))
    centers = _nums(d / f'km_{tag}_centers.txt').reshape(x.shape[1], k).T
    for name, ours, ref in (('centers', fit['centers'], centers),
                            ('withinss', fit['withinss'], _nums(d / f'km_{tag}_withinss.txt')),
                            ('tot/totss/betweenss',
                             [fit['tot_withinss'], fit['totss'], fit['betweenss']],
                             _nums(d / f'km_{tag}_tot.txt'))):
        _report(f'kmeans {tag} {name}', ours, ref)
        np.testing.assert_allclose(ours, ref, rtol=1e-10, atol=1e-10)
    r_warn = [w for w in (d / f'km_{tag}_warn.txt').read_text().splitlines() if w]
    assert [str(w.message) for w in caught] == r_warn


@pytest.mark.parametrize('tag', list(NICHE_CASES))
@pytest.mark.parametrize('nn', ['exact', 'annoy'])
def test_build_niche_assay_matches_seurat(oracle, tag, nn):
    d, _, tissues = oracle
    coords, labels, k, niches, seed = NICHE_CASES[tag]
    a = tissues[coords]
    ref = f'nb_{tag}_{nn}'
    assert (d / f'{ref}_cells.txt').read_text().split() == list(a.obs_names)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        out = build_niche_assay(a, coordinate_key='spatial', groupby=labels, n_neighbors=k,
                                n_niches=niches, random_seed=seed)
    meta = out.uns['niches']
    assert meta['groups'] == (d / f'{ref}_groups.txt').read_text().split()
    g = len(meta['groups'])
    ref_counts = _nums(d / f'{ref}_counts.txt').reshape(g, a.n_obs).T
    ref_scaled = _nums(d / f'{ref}_scaled.txt').reshape(g, a.n_obs).T
    np.testing.assert_array_equal(out.obsm['niches_counts'], ref_counts)
    _report(f'niche {ref} scaled', out.obsm['niches_scaled'], ref_scaled)
    np.testing.assert_array_equal(out.obsm['niches_scaled'], ref_scaled)
    np.testing.assert_array_equal(out.obs['niches'].astype(int).to_numpy(),
                                  _nums(d / f'{ref}_niches.txt'))
    r_warn = [w for w in (d / f'{ref}_warn.txt').read_text().splitlines() if w]
    assert [str(w.message) for w in caught] == r_warn
    assert 'niches' not in a.obs and 'niches' not in a.uns
