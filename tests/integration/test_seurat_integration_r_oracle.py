"""Exact-mode Seurat 6.0.1 oracle for IntegrateLayers(CCAIntegration/RPCAIntegration).

R side runs the real ``IntegrateLayers`` on a v5 object split by batch, with
``ScaleData`` on the joined layers and the same ``pca`` embedding. The declared
exact mode is forced with ``trace()`` and the call counts are asserted:
RunCCA.default's irlba and RunPCA.default's EigenGramPCA/irlba are replaced by
base ``svd``; FindIntegrationAnchors and FindWeights use ``nn.method='rann'``
(RANN kd-tree, eps=0); every NNHelper call is checked to be ``rann``. The
unmodified R default mode (irlba/EigenGramPCA + Annoy) is run afterwards as a
diagnostic only. Synthetic data only.
"""
from tests import _paths
import json
import os
import subprocess

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from sctidy.integration import seurat_integration as module
from sctidy.integration.seurat_integration import run_seurat_integration

R = _paths.RSCRIPT
R_ENV = _paths.r_env()
pytestmark = pytest.mark.skipif(not os.path.exists(R), reason='reference Rscript missing')
SIZES = {'B1': 150, 'B2': 125, 'B3': 110, 'B4': 104}
P, NPC = 220, 40
DEFAULTS = dict(dims=30, k_anchor=5, k_score=30, k_filter=None, k_weight=100, sd_weight=1.,
                dims_to_integrate=None, reference=None, sample_tree=None, preserve_order=False)
CASES = {
    'cca_2_default': dict(method='cca', batches=['B1', 'B2']),
    'rpca_2': dict(method='rpca', batches=['B1', 'B2'], k_weight=80),
    'cca_3_tree': dict(method='cca', batches=['B1', 'B2', 'B3']),
    'rpca_4_tree': dict(method='rpca', batches=['B1', 'B2', 'B3', 'B4'], k_weight=70),
    'cca_4_custom': dict(method='cca', batches=['B1', 'B2', 'B3', 'B4'], dims=12, k_anchor=4,
                         k_score=20, k_filter=60, k_weight=40, sd_weight=1.5,
                         dims_to_integrate=list(range(1, 16))),
    'rpca_4_reference': dict(method='rpca', batches=['B1', 'B2', 'B3', 'B4'], dims=15, k_weight=60,
                             reference=['B3']),
    'cca_4_two_references': dict(method='cca', batches=['B1', 'B2', 'B3', 'B4'], dims=20,
                                 reference=['B2', 'B4']),
    'rpca_3_user_tree': dict(method='rpca', batches=['B1', 'B2', 'B3'], k_weight=80,
                             sample_tree=[[-2, -3], [1, -1]], preserve_order=True),
    # Selected features all zero (or constant) within one batch: Seurat's RowVar screen
    # (CheckFeatures for CCA, PrepDR for RPCA) decides per batch; edits are HVG positions.
    'cca_2_zero': dict(method='cca', batches=['B1', 'B2'], edits=[('B2', range(0, 12), 0.)]),
    'cca_3_zero_tree': dict(method='cca', batches=['B1', 'B2', 'B3'],
                            edits=[('B1', range(10, 30), 0.), ('B3', range(30, 50), 0.)]),
    'cca_4_zero_filter': dict(method='cca', batches=['B1', 'B2', 'B3', 'B4'], dims=12, k_filter=60,
                              k_weight=40, edits=[('B4', range(0, 25), 0.)]),
    'rpca_3_zero_constant': dict(method='rpca', batches=['B1', 'B2', 'B3'], k_weight=80,
                                 edits=[('B2', range(0, 10), 0.), ('B3', range(10, 12), 1.5)]),
    # Default k.weight = 100 exceeds the unique anchor cells: Seurat stops in FindWeights.
    'rpca_2_default_error': dict(method='rpca', batches=['B1', 'B2']),
}
ERROR_CASES = {'rpca_2_default_error'}


def fixture(seed=7):
    rng = np.random.default_rng(seed)
    labels = np.concatenate([[b] * n for b, n in SIZES.items()])
    labels = labels[rng.permutation(len(labels))]                    # interleaved batches
    types = rng.integers(0, 4, len(labels))
    programs = rng.gamma(2., 1., (4, P)) + .4
    shifts = {b: rng.gamma(5., .2, P) for b in SIZES}
    rates = programs[types] * np.vstack([shifts[b] for b in labels]) * rng.uniform(.6, 1.4, (len(labels), 1))
    counts = rng.poisson(rates * 1.5)
    logn = np.log1p(counts / counts.sum(1, keepdims=True) * 1e4)
    a = ad.AnnData(logn, obs=pd.DataFrame({'batch': labels}, index=[f'cell{i:03d}' for i in range(len(labels))]),
                   var=pd.DataFrame(index=[f'g{i:03d}' for i in range(P)]))
    a.layers['lognorm'] = logn.copy()
    # Features: the first 200 genes that vary within every batch (no constant rows).
    ok = np.ones(P, dtype=bool)
    for b in SIZES:
        sub = logn[labels == b]
        ok &= sub.max(0) > sub.min(0)
    a.var['highly_variable'] = False
    a.var.iloc[np.flatnonzero(ok)[:200], a.var.columns.get_loc('highly_variable')] = True
    z = logn - logn.mean(0)
    z = z / z.std(0, ddof=1)
    u, s, vt = np.linalg.svd(z - z.mean(0), full_matrices=False)
    a.obsm['X_pca'] = u[:, :NPC] * s[:NPC]
    a.varm['PCs'] = vt[:NPC].T          # only carried into the R DimReduc (Seurat subsets loadings)
    return a


def _subset(a, batches, edits=()):
    sub = a[a.obs.batch.isin(batches).to_numpy()].copy()
    hvg = np.flatnonzero(sub.var.highly_variable.to_numpy())
    for batch, positions, value in edits:
        rows = np.flatnonzero((sub.obs.batch == batch).to_numpy())
        sub.layers['lognorm'][np.ix_(rows, hvg[list(positions)])] = value
    return sub


def _edits(sub, case):
    hvg = sub.var_names[sub.var.highly_variable.to_numpy()]
    return [dict(cells=list(sub.obs_names[(sub.obs.batch == b).to_numpy()]),
                 features=list(hvg[list(positions)]), value=value)
            for b, positions, value in case.get('edits', ())]


def _config(a, name, case):
    params = {**DEFAULTS, **{k: v for k, v in case.items() if k not in ('method', 'batches', 'edits')}}
    sub = _subset(a, case['batches'], case.get('edits', ()))
    order = list(pd.unique(sub.obs.batch))
    features = list(sub.var_names[sub.var.highly_variable.to_numpy()])
    return dict(name=name, method=case['method'], cells=list(sub.obs_names), features=features,
                dims=params['dims'], k_anchor=params['k_anchor'], k_score=params['k_score'],
                k_weight=params['k_weight'], sd_weight=params['sd_weight'], k_filter=params['k_filter'],
                dims_to_integrate=params['dims_to_integrate'],
                reference=None if params['reference'] is None else [order.index(r) + 1 for r in params['reference']],
                sample_tree=params['sample_tree'], preserve_order=params['preserve_order'],
                edits=_edits(sub, case))


R_SCRIPT = r'''
suppressPackageStartupMessages({library(Seurat); library(jsonlite)})
stopifnot(as.character(packageVersion("Seurat")) == "6.0.1")
cfg <- fromJSON("config.json", simplifyVector = FALSE)
dat <- as.matrix(read.csv("data.csv", row.names = 1, check.names = FALSE))
meta <- read.csv("meta.csv", row.names = 1, stringsAsFactors = FALSE)
pca <- as.matrix(read.csv("pca.csv", row.names = 1, check.names = FALSE))
loadings <- as.matrix(read.csv("loadings.csv", row.names = 1, check.names = FALSE))
colnames(loadings) <- paste0("PC_", seq_len(ncol(loadings)))
svd_cca <- 0L; svd_pca <- 0L; cca_calls <- 0L; pca_calls <- 0L; fia_calls <- 0L; fw_calls <- 0L
nn_methods <- character(); captured_anchors <- NULL; captured_tree <- NULL
checked <- list(); prepdr <- list()
trace("CheckFeatures", where = asNamespace("Seurat"), print = FALSE,
      exit = quote(checked <<- c(checked, list(as.character(returnValue())))))
for (f in c("PrepDR", "PrepDR5"))   # Assay (v3) and Assay5 RunPCA paths; same RowVar > 0 screen
  trace(f, where = asNamespace("Seurat"), print = FALSE,
        exit = quote(prepdr <<- c(prepdr, list(rownames(returnValue())))))
trace("IntegrateEmbeddings.IntegrationAnchorSet", where = asNamespace("Seurat"), print = FALSE,
      tracer = quote(captured_anchors <<- slot(anchorset, "anchors")))
trace("PairwiseIntegrateReference", where = asNamespace("Seurat"), print = FALSE,
      exit = quote(captured_tree <<- sample.tree))
trace("NNHelper", where = asNamespace("Seurat"), print = FALSE,
      tracer = quote(nn_methods <<- c(nn_methods, method)))
exact_on <- function() {
  trace("RunCCA.default", where = asNamespace("Seurat"), print = FALSE, tracer = quote({
    cca_calls <<- cca_calls + 1L
    irlba <- function(A, nv, ...) {
      svd_cca <<- svd_cca + 1L
      s <- svd(A, nu = nv, nv = nv); list(d = s$d[seq_len(nv)], u = s$u, v = s$v)
    }
  }))
  trace("RunPCA.default", where = asNamespace("Seurat"), print = FALSE, tracer = quote({
    pca_calls <<- pca_calls + 1L
    EigenGramPCA <- function(object, npcs, weight_by_var, nthreads) {
      svd_pca <<- svd_pca + 1L
      s <- svd(t(object), nu = npcs, nv = npcs)
      list(loadings = s$v, embeddings = sweep(s$u, 2, s$d[seq_len(npcs)], "*"),
           sdev = s$d[seq_len(npcs)] / sqrt(max(1, ncol(object) - 1)))
    }
    irlba <- function(A, nv, ...) {
      svd_pca <<- svd_pca + 1L
      s <- svd(A, nu = nv, nv = nv); list(d = s$d[seq_len(nv)], u = s$u, v = s$v)
    }
  }))
  trace("FindIntegrationAnchors", where = asNamespace("Seurat"), print = FALSE,
        tracer = quote({fia_calls <<- fia_calls + 1L; nn.method <- "rann"}))
  trace("FindWeights", where = asNamespace("Seurat"), print = FALSE,
        tracer = quote({fw_calls <<- fw_calls + 1L; nn.method <- "rann"}))
}
exact_off <- function() {
  for (f in c("RunCCA.default", "RunPCA.default", "FindIntegrationAnchors", "FindWeights"))
    untrace(f, where = asNamespace("Seurat"))
}
build <- function(cells, features, edits) {
  m <- dat[, cells, drop = FALSE]
  for (e in edits) m[unlist(e$features), unlist(e$cells)] <- e$value
  sp <- as(m, "CsparseMatrix")
  obj <- suppressWarnings(CreateSeuratObject(counts = sp, meta.data = meta[cells, , drop = FALSE]))
  LayerData(obj, assay = "RNA", layer = "data") <- sp
  obj[["RNA"]] <- split(obj[["RNA"]], f = obj$batch)
  obj <- ScaleData(obj, features = features, verbose = FALSE)
  emb <- pca[cells, , drop = FALSE]
  colnames(emb) <- paste0("PC_", seq_len(ncol(emb)))
  obj[["pca"]] <- CreateDimReducObject(embeddings = emb, loadings = loadings, key = "PC_",
                                        assay = "RNA")
  obj
}
run_case <- function(cc) {
  obj <- build(unlist(cc$cells), unlist(cc$features), cc$edits)
  args <- list(object = obj, method = if (cc$method == "cca") CCAIntegration else RPCAIntegration,
               orig.reduction = "pca", new.reduction = "integrated.dr",
               features = unlist(cc$features), dims = seq_len(cc$dims), k.anchor = cc$k_anchor,
               k.score = cc$k_score, k.weight = cc$k_weight, sd.weight = cc$sd_weight,
               preserve.order = cc$preserve_order, verbose = FALSE)
  if (!is.null(cc$k_filter)) args$k.filter <- cc$k_filter
  if (!is.null(cc$dims_to_integrate)) args$dims.to.integrate <- unlist(cc$dims_to_integrate)
  if (!is.null(cc$reference)) args$reference <- unlist(cc$reference)
  if (!is.null(cc$sample_tree))
    args$sample.tree <- matrix(unlist(cc$sample_tree), ncol = 2, byrow = TRUE)
  captured_anchors <<- NULL; captured_tree <<- NULL; checked <<- list(); prepdr <<- list()
  res <- tryCatch(suppressWarnings(do.call(IntegrateLayers, args)),
                  error = function(e) structure(conditionMessage(e), class = "oracle_error"))
  if (inherits(res, "oracle_error")) return(list(error = unclass(res)))
  emb <- Embeddings(res[["integrated.dr"]])
  list(layers = Layers(obj, search = "data"), cells = rownames(emb), embedding = unname(emb),
       anchors = as.list(captured_anchors), tree = captured_tree, checked = checked, prepdr = prepdr)
}
out <- list(exact = list(), default = list())
exact_on()
for (cc in cfg) {
  nn_methods <- character()
  r <- run_case(cc)
  r$nn_methods <- unique(nn_methods)
  out$exact[[cc$name]] <- r
}
out$counts <- list(cca_calls = cca_calls, svd_cca = svd_cca, pca_calls = pca_calls,
                   svd_pca = svd_pca, fia_calls = fia_calls, fw_calls = fw_calls)
exact_off()
for (cc in cfg) {
  nn_methods <- character()
  r <- run_case(cc)
  r$nn_methods <- unique(nn_methods)
  out$default[[cc$name]] <- r
}
out$versions <- list(seurat = as.character(packageVersion("Seurat")),
                     seuratobject = as.character(packageVersion("SeuratObject")),
                     r = R.version.string)
writeLines(toJSON(out, auto_unbox = TRUE, digits = NA, null = "null"), "out.json")
'''


@pytest.fixture(scope='module')
def oracle(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('seurat_integration')
    a = fixture()
    pd.DataFrame(a.layers['lognorm'].T, index=a.var_names, columns=a.obs_names).to_csv(
        tmp / 'data.csv', float_format='%.17g')
    a.obs[['batch']].to_csv(tmp / 'meta.csv')
    pd.DataFrame(a.obsm['X_pca'], index=a.obs_names).to_csv(tmp / 'pca.csv', float_format='%.17g')
    pd.DataFrame(a.varm['PCs'], index=a.var_names).to_csv(tmp / 'loadings.csv', float_format='%.17g')
    (tmp / 'config.json').write_text(json.dumps([_config(a, n, c) for n, c in CASES.items()]))
    (tmp / 'oracle.R').write_text(R_SCRIPT)
    run = subprocess.run([R, '--vanilla', 'oracle.R'], cwd=tmp, env=R_ENV, capture_output=True,
                         text=True, timeout=1500)
    assert run.returncode == 0, run.stderr[-4000:]
    return a, json.loads((tmp / 'out.json').read_text())


def _python(a, case, monkeypatch):
    params = {**DEFAULTS, **{k: v for k, v in case.items() if k not in ('method', 'batches', 'edits')}}
    captured = {}
    original = module._find_anchors

    def spy(*args, **kwargs):
        captured['anchors'], captured['counts'] = original(*args, **kwargs)
        return captured['anchors'], captured['counts']
    monkeypatch.setattr(module, '_find_anchors', spy)
    out = run_seurat_integration(_subset(a, case['batches'], case.get('edits', ())), source='layer:lognorm',
                                 batch_column='batch', method=case['method'], **params)
    monkeypatch.undo()
    return out, captured['anchors']


def _strings(value):
    # jsonlite auto_unbox turns length-1 character vectors into scalars.
    return [value] if isinstance(value, str) else list(value)


def _r_anchors(r):
    frame = pd.DataFrame(r['anchors'])
    return frame[['cell1', 'cell2', 'score', 'dataset1', 'dataset2']]


@pytest.mark.parametrize('name', sorted(ERROR_CASES))
def test_seurat_errors_are_reproduced(oracle, name):
    a, out = oracle
    case = CASES[name]
    params = {**DEFAULTS, **{k: v for k, v in case.items() if k not in ('method', 'batches', 'edits')}}
    for mode in ('exact', 'default'):
        assert set(out[mode][name]) == {'error', 'nn_methods'}
    with pytest.raises(ValueError) as caught:
        run_seurat_integration(_subset(a, case['batches']), source='layer:lognorm',
                               batch_column='batch', method=case['method'], **params)
    assert str(caught.value) == out['exact'][name]['error']


@pytest.mark.parametrize('name', [n for n in CASES if n not in ERROR_CASES])
def test_exact_mode_matches_seurat(oracle, name, monkeypatch):
    a, out = oracle
    r = out['exact'][name]
    case = CASES[name]
    result, anchors = _python(a, case, monkeypatch)
    record = result.uns['sctidy']['integration']['run_seurat_integration'][f'X_integrated_{case["method"]}']
    assert _strings(r['nn_methods']) == ['rann']
    assert _strings(r['layers']) == [f'data.{b}' for b in record['batch_order']]
    ra = _r_anchors(r)
    assert len(ra) == len(anchors) == record['n_anchors']
    for column in ('cell1', 'cell2', 'dataset1', 'dataset2'):
        np.testing.assert_array_equal(ra[column].to_numpy(dtype=int), anchors[column].to_numpy() + 1)
    np.testing.assert_allclose(anchors.score.to_numpy(), ra.score.to_numpy(), rtol=0, atol=1e-12)
    if case.get('reference') is None or len(case['reference']) > 1:
        np.testing.assert_array_equal(np.asarray(r['tree']), np.asarray(record['sample_tree']))
    embedding = pd.DataFrame(np.asarray(r['embedding']), index=r['cells'])
    expected = embedding.loc[result.obs_names].to_numpy()
    got = result.obsm[f'X_integrated_{case["method"]}']
    assert got.shape == expected.shape
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-10)


def test_exact_mode_was_forced(oracle):
    counts = oracle[1]['counts']
    n_cca = sum(c['method'] == 'cca' for c in CASES.values())
    n_rpca = len(CASES) - n_cca
    assert counts['fia_calls'] == len(CASES) and counts['fw_calls'] > 0
    assert counts['cca_calls'] > 0 and counts['svd_cca'] == counts['cca_calls']
    # One per-batch PCA in every RPCA case, every one through the exact replacement.
    batches = sum(len(c['batches']) for c in CASES.values() if c['method'] == 'rpca')   # incl. error case
    assert counts['pca_calls'] == batches and counts['svd_pca'] == batches and n_rpca > 0


def test_r_default_mode_gap_is_reported(oracle, monkeypatch):
    a, out = oracle
    rows = []
    for name, case in CASES.items():
        if name in ERROR_CASES:
            continue
        r = out['default'][name]
        assert _strings(r['nn_methods']) == ['annoy']
        result, anchors = _python(a, case, monkeypatch)
        ra = _r_anchors(r)
        key = lambda f, off: set(zip(f.cell1 + off, f.cell2 + off, f.dataset1 + off, f.dataset2 + off))
        mine, theirs = key(anchors, 1), key(ra.astype({'cell1': int, 'cell2': int, 'dataset1': int, 'dataset2': int}), 0)
        embedding = pd.DataFrame(np.asarray(r['embedding']), index=r['cells']).loc[result.obs_names].to_numpy()
        got = result.obsm[f'X_integrated_{case["method"]}']
        diff = np.abs(got - embedding)
        rows.append((name, len(mine & theirs) / len(mine | theirs), float(diff.max()),
                     float(diff.max() / np.abs(embedding).max())))
    print('\nR default mode (irlba/EigenGramPCA + Annoy) vs scTidy exact mode:')
    for name, jaccard, max_abs, rel in rows:
        print(f'  {name}: anchor Jaccard={jaccard:.4f} max|diff|={max_abs:.3g} (relative {rel:.3g})')
    assert all(0 < jaccard <= 1 for _, jaccard, _, _ in rows)


def _expected_features(a, case):
    """Per-pair (CCA, after both CheckFeatures) or per-batch (RPCA PrepDR) kept features."""
    sub = _subset(a, case['batches'], case.get('edits', ()))
    genes = sub.var_names[sub.var.highly_variable.to_numpy()]
    x = sub.layers['lognorm'][:, sub.var.highly_variable.to_numpy()]
    batches = [np.flatnonzero((sub.obs.batch == b).to_numpy()) for b in pd.unique(sub.obs.batch)]
    if case['method'] == 'rpca':
        return [list(genes[~module._rowvar_is_zero(module._scale(x[c]))]) for c in batches]
    order = np.concatenate(batches)
    scaled = np.empty_like(x)
    scaled[order] = module._scale(x[order])
    zero = [module._rowvar_is_zero(scaled[c]) for c in batches]
    pairs = sorted(((i, j) for j in range(len(batches)) for i in range(j)), key=lambda p: (p[1], p[0]))
    if case.get('reference'):
        refs = [list(pd.unique(sub.obs.batch)).index(r) for r in case['reference']]
        pairs = [(i, j) for i, j in pairs if i in refs or j in refs]
    return [list(genes[~(zero[i] | zero[j])]) for i, j in pairs], zero


@pytest.mark.parametrize('name', [n for n in CASES if n not in ERROR_CASES])
def test_zero_variance_screens_match_seurat(oracle, name):
    a, out = oracle
    case = CASES[name]
    r = out['exact'][name]
    if case['method'] == 'cca':
        expected, zero = _expected_features(a, case)
        # CheckFeatures runs on object1 then object2; the second result is the pair's set.
        assert [_strings(f) for f in r['checked'][1::2]] == expected
        assert not r['prepdr']
        if case.get('edits'):
            order = list(case['batches'])
            decided = np.concatenate([zero[order.index(b)][list(pos)] for b, pos, _ in case['edits']])
            assert decided.any() and not decided.all()     # both drop and keep decisions exercised
    else:
        expected = _expected_features(a, case)
        assert [_strings(f) for f in r['prepdr']] == expected
        if case.get('edits'):
            n_hvg = int(a.var.highly_variable.sum())
            assert any(len(f) < n_hvg for f in expected)    # some within-batch feature dropped


ROWVAR_R = r'''
suppressPackageStartupMessages(library(Seurat))
stopifnot(as.character(packageVersion("Seurat")) == "6.0.1")
set.seed(11)
n <- c(2:80, 97, 128, 129, 130, 131, 255, 1000, 1001, 1002, 1003, 4096, 24562)
rows <- list()
for (k in n) {
  cs <- c(-runif(6, 0.001, 3), runif(4, 0, 10), 0.25, -0.1, 1/3)
  m <- matrix(rep(cs, times = k), nrow = length(cs))
  v <- Seurat:::RowVar(m)
  rows[[length(rows) + 1]] <- data.frame(n = k, c = sprintf("%.17g", cs), zero = v == 0)
}
write.csv(do.call(rbind, rows), "rowvar.csv", row.names = FALSE)
'''


def test_rowvar_emulation_matches_seurat(tmp_path):
    (tmp_path / 'rowvar.R').write_text(ROWVAR_R)
    run = subprocess.run([R, '--vanilla', 'rowvar.R'], cwd=tmp_path, env=R_ENV, capture_output=True,
                         text=True, timeout=600)
    assert run.returncode == 0, run.stderr[-3000:]
    table = pd.read_csv(tmp_path / 'rowvar.csv', dtype={'c': str})
    got = [bool(module._rowvar_is_zero(np.full((n, 1), float(c)))[0]) for n, c in zip(table.n, table.c)]
    assert got == table.zero.astype(bool).tolist()
    assert table.zero.any() and not table.zero.all()


# CCAIntegration reads the user's scale.data: ScaleData(vars.to.regress=...) changes the anchors.
# R runs NormalizeData -> FindVariableFeatures -> ScaleData(vars.to.regress='covar') -> RunPCA ->
# IntegrateLayers(CCAIntegration) in the same exact mode; Python is fed R's regressed scale.data
# (scale_source) and R's PCA, and must reproduce R's integrated.dr.
REGRESS_R = r'''
suppressPackageStartupMessages({library(Seurat); library(jsonlite)})
stopifnot(as.character(packageVersion("Seurat")) == "6.0.1")
counts <- as.matrix(read.csv("counts.csv", row.names = 1, check.names = FALSE))
meta <- read.csv("meta.csv", row.names = 1, stringsAsFactors = FALSE)
svd_cca <- 0L; cca_calls <- 0L; nn_methods <- character()
trace("RunCCA.default", where = asNamespace("Seurat"), print = FALSE, tracer = quote({
  cca_calls <<- cca_calls + 1L
  irlba <- function(A, nv, ...) {
    svd_cca <<- svd_cca + 1L
    s <- svd(A, nu = nv, nv = nv); list(d = s$d[seq_len(nv)], u = s$u, v = s$v)
  }
}))
trace("FindIntegrationAnchors", where = asNamespace("Seurat"), print = FALSE,
      tracer = quote(nn.method <- "rann"))
trace("FindWeights", where = asNamespace("Seurat"), print = FALSE,
      tracer = quote(nn.method <- "rann"))
trace("NNHelper", where = asNamespace("Seurat"), print = FALSE,
      tracer = quote(nn_methods <<- c(nn_methods, method)))
obj <- CreateSeuratObject(counts = as(counts, "CsparseMatrix"), meta.data = meta)
obj[["RNA"]] <- split(obj[["RNA"]], f = obj$batch)
obj <- NormalizeData(obj, verbose = FALSE)
obj <- FindVariableFeatures(obj, nfeatures = 150, verbose = FALSE)
obj <- ScaleData(obj, vars.to.regress = "covar", verbose = FALSE)
obj <- RunPCA(obj, npcs = 30, verbose = FALSE)
res <- IntegrateLayers(obj, method = CCAIntegration, orig.reduction = "pca",
                       new.reduction = "integrated.dr", dims = 1:20, verbose = FALSE)
joined <- JoinLayers(obj)
data <- LayerData(joined, layer = "data")
scaled <- LayerData(obj, layer = "scale.data")
features <- VariableFeatures(obj)
stopifnot(setequal(rownames(scaled), features))
emb <- Embeddings(res[["integrated.dr"]])
pca <- Embeddings(obj[["pca"]])
out <- list(layers = Layers(obj, search = "data"), features = features,
            data_cells = colnames(data), data_genes = rownames(data),
            data = unname(as.matrix(data)), scale_cells = colnames(scaled), scale_genes = rownames(scaled), scaled = unname(scaled),
            pca_cells = rownames(pca), pca = unname(pca), cells = rownames(emb),
            embedding = unname(emb), nn_methods = unique(nn_methods),
            cca_calls = cca_calls, svd_cca = svd_cca)
writeLines(toJSON(out, auto_unbox = TRUE, digits = NA, null = "null"), "out.json")
'''


def _regress_fixture(seed=21):
    rng = np.random.default_rng(seed)
    sizes = {'B1': 150, 'B2': 125, 'B3': 110}
    labels = np.concatenate([[b] * n for b, n in sizes.items()])
    labels = labels[rng.permutation(len(labels))]
    labels[:3] = ['B1', 'B2', 'B3']                     # first appearance = sorted (split order)
    types = rng.integers(0, 4, len(labels))
    programs = rng.gamma(2., 1., (4, P)) + .4
    shifts = {b: rng.gamma(5., .2, P) for b in sizes}
    covar = rng.uniform(0., 1., len(labels))
    # covar drives a library-size-like program so the regression matters.
    rates = (programs[types] * np.vstack([shifts[b] for b in labels]) *
             (1 + 1.5 * np.outer(covar, rng.uniform(0, 1, P))))
    counts = rng.poisson(rates * 1.5)
    obs = pd.DataFrame({'batch': labels, 'covar': covar}, index=[f'cell{i:03d}' for i in range(len(labels))])
    return counts, obs


def test_cca_scale_source_regressed_matches_seurat(tmp_path):
    counts, obs = _regress_fixture()
    genes = [f'g{i:03d}' for i in range(P)]
    pd.DataFrame(counts.T, index=genes, columns=obs.index).to_csv(tmp_path / 'counts.csv')
    obs.to_csv(tmp_path / 'meta.csv', float_format='%.17g')
    (tmp_path / 'regress.R').write_text(REGRESS_R)
    run = subprocess.run([R, '--vanilla', 'regress.R'], cwd=tmp_path, env=R_ENV, capture_output=True,
                         text=True, timeout=900)
    assert run.returncode == 0, run.stderr[-4000:]
    r = json.loads((tmp_path / 'out.json').read_text())
    assert _strings(r['nn_methods']) == ['rann'] and r['cca_calls'] > 0 and r['svd_cca'] == r['cca_calls']
    assert _strings(r['layers']) == ['data.B1', 'data.B2', 'data.B3']
    cells = list(obs.index)
    data = pd.DataFrame(np.asarray(r['data'], dtype=float).T, index=r['data_cells'],
                        columns=r['data_genes']).loc[cells, genes].to_numpy()
    features = _strings(r['features'])
    scaled_r = pd.DataFrame(np.asarray(r['scaled'], dtype=float).T, index=r['scale_cells'],
                            columns=_strings(r['scale_genes'])).loc[cells, features]
    a = ad.AnnData(data.copy(), obs=obs.copy(), var=pd.DataFrame(index=genes))
    a.layers['lognorm'] = data
    full = np.zeros_like(data)
    full[:, pd.Index(genes).get_indexer(features)] = scaled_r.to_numpy()
    a.layers['scaled'] = full
    a.obsm['X_pca'] = pd.DataFrame(np.asarray(r['pca']), index=r['pca_cells']).loc[cells].to_numpy()
    out = run_seurat_integration(a, source='layer:lognorm', batch_column='batch', method='cca',
                                 features=features, dims=20, scale_source='layer:scaled')
    expected = pd.DataFrame(np.asarray(r['embedding']), index=r['cells']).loc[cells].to_numpy()
    got = out.obsm['X_integrated_cca']
    assert got.shape == expected.shape
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-10)
    # The regression changes the result: the default (recomputed, unregressed) scale differs.
    plain = run_seurat_integration(a, source='layer:lognorm', batch_column='batch', method='cca',
                                   features=features, dims=20)
    assert np.abs(plain.obsm['X_integrated_cca'] - expected).max() > 1e-6
