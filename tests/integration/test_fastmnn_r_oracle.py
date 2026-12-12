"""Exact-mode batchelor 1.30.0 oracle for fastMNN / reducedMNN.

R side runs the real ``fastMNN(x, batch = factor(...), subset.row = ...,
BSPARAM = ExactParam())`` and ``reducedMNN(x, batch = ...)`` on fixed-seed
synthetic data passed as raw float64 (no decimal round trip). Exact mode is
asserted with ``trace()``: every SVD goes through ``BiocSingular::runExactSVD``
(irlba never called) and every ``queryKNN`` call receives the requested
BNPARAM class. Main runs: R's default ``KmknnParam()`` vs scTidy's default
``nn_method='kmknn'``, including four tie-heavy fixtures (coarse 3-D / 2-D
grids, duplicated embedding rows, duplicated expression cells) where exactly
tied distances occur in both the MNN search and the tricube step, so the KMKNN
tie order decides pairs and corrections. Additional R runs: ``ExhaustiveParam``
for every case vs ``nn_method='exhaustive'`` (the batch-9 rule), ``deferred =
FALSE`` for every fastMNN case (PCA engine only), and the unmodified R default
(``IrlbaParam``) as a reported gap. Synthetic data only.
"""
from tests import _paths
import json
import os
import subprocess
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from sctidy.integration import _fastmnn_core as core
from sctidy.integration.fastmnn import run_fastmnn

R = _paths.RSCRIPT
R_ENV = _paths.r_env()
pytestmark = pytest.mark.skipif(not os.path.exists(R), reason='reference Rscript missing')
SIZES = {'B1': 160, 'B2': 140, 'B3': 120, 'B4': 110, 'B5': 100}
P, N_FEATURES, N_PCS = 300, 250, 30
ALL = ['B1', 'B2', 'B3', 'B4']
CASES = {
    'two_default': dict(batches=['B1', 'B2']),
    'three_default': dict(batches=['B1', 'B2', 'B3']),
    'four_tree_order': dict(batches=ALL, merge_order=[['B3', 'B1'], ['B4', 'B2']]),
    'three_progressive_order': dict(batches=['B1', 'B2', 'B3'], merge_order=['B3', 'B1', 'B2']),
    'cos_norm_false': dict(batches=['B1', 'B2', 'B3'], cos_norm=False),
    'custom_k_ndist_d': dict(batches=ALL, k=7, n_dist=1.5, n_comps=15),
    'prop_k': dict(batches=['B1', 'B2', 'B3'], k=5, prop_k=0.1),
    'min_batch_skip': dict(batches=['B1', 'B5', 'B3'], merge_order=['B1', 'B5', 'B3'], min_batch_skip=0.4),
    'weights_correct_all_variance': dict(batches=['B1', 'B2', 'B3'], weights={'B1': 1., 'B2': 2., 'B3': 0.5},
                                         correct_all=True, get_variance=True),
    'weights_tree_false_d': dict(batches=ALL, weights=[['B1', 'B2'], 'B3', 'B4'], n_comps=20),
    'weights_false': dict(batches=['B1', 'B2', 'B3'], weights=False, min_batch_skip=None),
    'auto_merge': dict(batches=ALL + ['B5'], auto_merge=True),
    'reduced_default': dict(batches=['B1', 'B2', 'B3'], reduction='pca'),
    'reduced_order_na': dict(batches=ALL, reduction='pca', merge_order=['B2', ['B4', 'B1'], 'B3'],
                             min_batch_skip=None, k=12, n_dist=2.),
    'reduced_auto_small_batch': dict(batches=['B1', 'B2', 'B3'], reduction='pca', auto_merge=True,
                                     limit={'B2': 15}),
    # Tie-heavy fixtures: exactly equal distances in the MNN search and the tricube step.
    'reduced_ties': dict(batches=['B1', 'B2', 'B3'], reduction='grid', k=10),
    'reduced_grid2_auto': dict(batches=ALL, reduction='grid2', k=8, auto_merge=True),
    'reduced_dup_prop_k': dict(batches=['B1', 'B2', 'B3'], reduction='dup', k=5, prop_k=0.1, n_dist=2.),
    'fastmnn_dup_cells': dict(batches=['B1', 'B2', 'B3'], repeat=3, k=10, n_comps=10),
}
TIE_CASES = ('reduced_ties', 'reduced_grid2_auto', 'reduced_dup_prop_k', 'fastmnn_dup_cells')
DUPLICATE_ONLY = ('fastmnn_dup_cells',)          # exact duplicates, no distinct equidistant points
REDUCTIONS = {'pca': N_PCS, 'grid': 3, 'grid2': 2, 'dup': 4}
FASTMNN = [n for n, c in CASES.items() if 'reduction' not in c]
SKIP_THRESHOLD_CASE = 'min_batch_skip'
DEFAULT_GAP_CASES = ('two_default', 'three_default')
# R-environment messages with no scTidy counterpart: batchelor's cosineNorm calls
# scuttle::normalizeCounts, deprecated in favour of scrapper (no numeric effect).
R_ONLY_WARNINGS = ("'normalizeCounts' is deprecated.",)


def fixture(seed=20261129):
    rng = np.random.default_rng(seed)
    labels = np.concatenate([[b] * n for b, n in SIZES.items()])
    labels = labels[rng.permutation(len(labels))]                     # interleaved batches
    types = rng.integers(0, 5, len(labels))
    programs = rng.gamma(2., 1., (5, P)) + .3
    shifts = {b: rng.gamma(4., .25, P) for b in SIZES}
    shifts['B5'] = shifts['B1'] * rng.uniform(.97, 1.03, P)            # near-zero batch effect
    rates = programs[types] * np.vstack([shifts[b] for b in labels]) * rng.uniform(.5, 1.5, (len(labels), 1))
    counts = rng.poisson(rates * 2.)
    logn = np.log1p(counts / counts.sum(1, keepdims=True) * 1e4)
    a = ad.AnnData(logn, obs=pd.DataFrame({'batch': labels}, index=[f'cell{i:03d}' for i in range(len(labels))]),
                   var=pd.DataFrame(index=[f'g{i:03d}' for i in range(P)]))
    a.var['highly_variable'] = np.arange(P) < N_FEATURES
    z = logn[:, :N_FEATURES] - logn[:, :N_FEATURES].mean(0)
    u, s, _ = np.linalg.svd(z, full_matrices=False)
    a.obsm['X_pca'] = u[:, :N_PCS] * s[:N_PCS]
    # Coarse 3-D grid of the first PCs: many exactly equal neighbour distances.
    a.obsm['X_grid'] = np.round(a.obsm['X_pca'][:, :3] / np.abs(a.obsm['X_pca'][:, :3]).max() * 4) / 2
    # Coarse 2-D grid (wider spacing on PC2), and a coarse 4-D grid whose rows come in
    # identical triples (cells 3j..3j+2 copy cell 3j), spread across batches.
    pcs = a.obsm['X_pca']
    a.obsm['X_grid2'] = np.round(pcs[:, :2] / np.abs(pcs[:, :2]).max(0) * [6, 3])
    a.obsm['X_dup'] = np.round(pcs[np.arange(a.n_obs) // 3 * 3, :4] / np.abs(pcs[:, :4]).max(0) * 3)
    return a


def _subset(a, case):
    keep = a.obs.batch.isin(case['batches']).to_numpy()
    for batch, n in case.get('limit', {}).items():
        rows = np.flatnonzero((a.obs.batch == batch).to_numpy())
        keep[rows[n:]] = False
    src = np.flatnonzero(keep)
    if 'repeat' in case:                   # duplicated cells: every other kept cell appears `repeat` times
        src = np.repeat(src, np.where(np.arange(len(src)) % 2 == 0, case['repeat'], 1))
    with warnings.catch_warnings():         # repeated cells: names made unique right below
        warnings.filterwarnings('ignore', 'Observation names are not unique')
        sub = a[src].copy()
    sub.obs_names = [f'{n}_{j}' for j, n in enumerate(sub.obs_names)]
    sub.obs['src'] = src
    sub.obs['batch'] = pd.Categorical(sub.obs.batch, categories=case['batches'])
    return sub


def _params(case):
    out = {k: v for k, v in case.items() if k not in ('batches', 'limit', 'repeat')}
    return out


def _r_config(a, name, case):
    sub = _subset(a, case)
    return dict(name=name, mode='reduction' if 'reduction' in case else 'expression',
                cells=[int(i) for i in sub.obs.src], levels=case['batches'],
                batch=list(sub.obs.batch.astype(str)), reduction=case.get('reduction'),
                k=case.get('k', 20), prop_k=case.get('prop_k'), cos_norm=case.get('cos_norm', True),
                ndist=case.get('n_dist', 3), d=case.get('n_comps', 50), weights=case.get('weights'),
                merge_order=case.get('merge_order'), auto_merge=case.get('auto_merge', False),
                min_batch_skip=case.get('min_batch_skip', 0), na_skip='min_batch_skip' in case and
                case['min_batch_skip'] is None, correct_all=case.get('correct_all', False),
                get_variance=case.get('get_variance', False), gap=name in DEFAULT_GAP_CASES)


R_SCRIPT = r'''
suppressPackageStartupMessages({library(batchelor); library(BiocSingular); library(BiocNeighbors)
  library(SingleCellExperiment); library(jsonlite)})
stopifnot(as.character(packageVersion("batchelor")) == "1.30.0")
cfg <- fromJSON("config.json", simplifyVector = FALSE)
dims <- fromJSON("dims.json")
expr <- matrix(readBin("expr.bin", "double", n = dims$ngenes * dims$ncells, endian = "little"),
               dims$ngenes, dims$ncells)
rownames(expr) <- unlist(dims$genes)
emb <- Map(function(nm, nc) matrix(readBin(paste0(nm, ".bin"), "double", n = dims$ncells * nc,
                                            endian = "little"), dims$ncells, nc),
           names(dims$reductions), dims$reductions)
features <- unlist(dims$features)
n_exact <- 0L; n_irlba <- 0L; bn_classes <- character()
trace("runExactSVD", where = asNamespace("BiocSingular"), print = FALSE,
      tracer = quote(n_exact <<- n_exact + 1L))
trace("runIrlbaSVD", where = asNamespace("BiocSingular"), print = FALSE,
      tracer = quote(n_irlba <<- n_irlba + 1L))
trace("queryKNN", where = asNamespace("BiocNeighbors"), print = FALSE,
      tracer = quote(bn_classes <<- c(bn_classes, class(BNPARAM)[1])))
tree <- function(x) if (is.list(x)) lapply(x, tree) else x
run_case <- function(cc, bsparam, bnparam, deferred = TRUE) {
  cells <- unlist(cc$cells) + 1L
  batch <- factor(unlist(cc$batch), levels = unlist(cc$levels))
  mbs <- if (isTRUE(cc$na_skip)) NA else cc$min_batch_skip
  mo <- if (is.null(cc$merge_order)) NULL else tree(cc$merge_order)
  bn <- if (bnparam == "kmknn") KmknnParam() else ExhaustiveParam()
  bn_classes <<- character()
  warn <- character()
  res <- withCallingHandlers({
    if (cc$mode == "expression") {
      w <- cc$weights
      if (is.list(w) && !any(vapply(w, is.list, TRUE)) && all(vapply(w, is.numeric, TRUE))) w <- unlist(w)
      if (is.list(w)) w <- tree(w)
      fastMNN(expr[, cells, drop = FALSE], batch = batch, k = cc$k, prop.k = cc$prop_k,
              cos.norm = cc$cos_norm, ndist = cc$ndist, d = cc$d, deferred = deferred, weights = w,
              get.variance = cc$get_variance, merge.order = mo, auto.merge = cc$auto_merge,
              min.batch.skip = mbs, subset.row = features, correct.all = cc$correct_all,
              BSPARAM = bsparam, BNPARAM = bn)
    } else {
      reducedMNN(emb[[cc$reduction]][cells, , drop = FALSE], batch = batch, k = cc$k,
                 prop.k = cc$prop_k, ndist = cc$ndist, merge.order = mo, auto.merge = cc$auto_merge,
                 min.batch.skip = mbs, BNPARAM = bn)
    }
  }, warning = function(w) {warn <<- c(warn, conditionMessage(w)); invokeRestart("muffleWarning")})
  if (cc$mode == "expression") {
    mi <- metadata(res)$merge.info
    out <- list(corrected = unname(reducedDim(res, "corrected")), rotation = unname(rowData(res)$rotation),
                rotation_genes = rownames(res), var_explained = metadata(res)$pca.info$var.explained,
                var_total = metadata(res)$pca.info$var.total)
  } else {
    mi <- metadata(res)$merge.info
    out <- list(corrected = unname(as.matrix(res$corrected)))
  }
  out$left <- lapply(mi$left, as.character); out$right <- lapply(mi$right, as.character)
  out$pairs <- lapply(mi$pairs, function(p) list(left = p$left, right = p$right))
  out$batch_size <- as.numeric(mi$batch.size); out$skipped <- mi$skipped
  out$lost_var <- unname(as.matrix(mi$lost.var)); out$lost_var_names <- colnames(mi$lost.var)
  out$bn_classes <- unique(bn_classes); out$warnings <- unique(warn)
  out
}
out <- list(main = list(), exhaustive = list(), deferred_false = list(), irlba = list())
for (cc in cfg) {
  out$main[[cc$name]] <- run_case(cc, ExactParam(), "kmknn")
  out$exhaustive[[cc$name]] <- run_case(cc, ExactParam(), "exhaustive")
  if (cc$mode == "expression") out$deferred_false[[cc$name]] <- run_case(cc, ExactParam(), "kmknn", FALSE)
}
out$counts_exact <- list(exact = n_exact, irlba = n_irlba)
for (cc in cfg) if (isTRUE(cc$gap)) {set.seed(1000); out$irlba[[cc$name]] <- run_case(cc, IrlbaParam(), "kmknn")}
out$counts_all <- list(exact = n_exact, irlba = n_irlba)
out$versions <- lapply(c(batchelor = "batchelor", BiocNeighbors = "BiocNeighbors", BiocSingular = "BiocSingular",
                         ScaledMatrix = "ScaledMatrix", ResidualMatrix = "ResidualMatrix"),
                       function(p) as.character(packageVersion(p)))
out$versions$r <- R.version.string
writeLines(toJSON(out, auto_unbox = TRUE, digits = NA, null = "null", na = "null"), "out.json")
'''


@pytest.fixture(scope='module')
def oracle(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('fastmnn')
    a = fixture()
    np.ascontiguousarray(a.X.T, dtype='<f8').T.tofile(tmp / 'expr.bin')   # genes x cells, column-major
    for name, ncol in REDUCTIONS.items():
        assert a.obsm['X_' + name].shape[1] == ncol
        np.asfortranarray(a.obsm['X_' + name], dtype='<f8').T.tofile(tmp / f'{name}.bin')
    (tmp / 'dims.json').write_text(json.dumps(dict(
        ngenes=a.n_vars, ncells=a.n_obs, genes=list(a.var_names),
        reductions=REDUCTIONS,
        features=list(a.var_names[a.var.highly_variable.to_numpy()]))))
    (tmp / 'config.json').write_text(json.dumps([_r_config(a, n, c) for n, c in CASES.items()]))
    (tmp / 'oracle.R').write_text(R_SCRIPT)
    run = subprocess.run([R, '--vanilla', 'oracle.R'], cwd=tmp, env=R_ENV, capture_output=True,
                         text=True, timeout=1800)
    assert run.returncode == 0, run.stderr[-4000:]
    return a, json.loads((tmp / 'out.json').read_text())


_cache = {}


class _TieLog:
    """Wraps ``core.query_knn`` and counts, per call site, query rows whose k-NN
    result depends on the tie rule: exactly equal raw distances inside the k
    results (order) or straddling the k-th position (choice)."""

    def __init__(self):
        self.rows = {'find_mutual_nns': 0, 'tricube_weighted_correction': 0}
        self._orig = core.query_knn

    def __call__(self, data, query, k, **kw):
        import sys
        caller = sys._getframe(1).f_code.co_name
        d2 = core._raw_distances(query, data)
        kk = min(k, len(data))
        srt = np.sort(d2, axis=1)
        kth = srt[:, kk - 1]
        tied = (np.diff(srt[:, :kk], axis=1) == 0).any(axis=1) | ((d2 <= kth[:, None]).sum(axis=1) > kk)
        self.rows[caller] = self.rows.get(caller, 0) + int(tied.sum())
        return self._orig(data, query, k, **kw)


def _python(a, name, nn_method='kmknn'):
    key = (name, nn_method)
    if key not in _cache:
        sub = _subset(a, CASES[name])
        source = {} if 'reduction' in CASES[name] else dict(source='X')
        ties = _TieLog()
        core.query_knn = ties
        try:
            with _Recorder() as rec:
                out = run_fastmnn(sub, batch_column='batch', nn_method=nn_method, **source,
                                  **_params(CASES[name]))
        finally:
            core.query_knn = ties._orig
        _cache[key] = (sub, out, out.uns['sctidy']['integration']['run_fastmnn']['X_fastmnn'], rec.messages,
                       ties.rows)
    return _cache[key]


class _Recorder:
    def __enter__(self):
        self._ctx = warnings.catch_warnings(record=True)
        self._list = self._ctx.__enter__()
        warnings.simplefilter('always')
        return self

    def __exit__(self, *exc):
        self.messages = sorted({str(w.message) for w in self._list})
        return self._ctx.__exit__(*exc)


def _matrix(value, ncol=None):
    m = np.asarray(value, dtype=float)
    if m.ndim == 1 and ncol is not None:
        m = m.reshape(-1, ncol)
    return m


def _strings(value):
    return [value] if isinstance(value, str) else list(value)


def _ints(value):
    return np.atleast_1d(np.asarray(value, dtype=np.int64))


def _signs(r_rot, p_rot):
    """Per-component sign of the R rotation relative to scTidy's (LAPACK output;
    neither R nor scTidy fixes singular-vector signs)."""
    return np.where(np.sum(r_rot * p_rot, axis=0) < 0, -1., 1.)


def _check(a, name, r, *, tol=1e-10, nn_method='kmknn'):
    sub, out, rec, py_warnings, _ = _python(a, name, nn_method)
    assert rec['nn_method'] == nn_method
    merges = [rec['merges'][str(i)] for i in range(1, len(rec['merges']) + 1)]
    assert [_strings(x) for x in r['left']] == [m['left'] for m in merges]
    assert [_strings(x) for x in r['right']] == [m['right'] for m in merges]
    for m, rp in zip(merges, r['pairs']):
        np.testing.assert_array_equal(np.asarray(m['pairs_left']) + 1, _ints(rp['left']))
        np.testing.assert_array_equal(np.asarray(m['pairs_right']) + 1, _ints(rp['right']))
        assert m['n_pairs'] == len(_ints(rp['left']))
    assert [m['skipped'] for m in merges] == list(np.atleast_1d(r['skipped']))
    sizes = [np.nan if m['batch_size'] is None else m['batch_size'] for m in merges]
    r_sizes = [np.nan if v is None else v for v in np.atleast_1d(r['batch_size']).tolist()]
    np.testing.assert_allclose(sizes, r_sizes, rtol=0, atol=tol, equal_nan=True)
    finite = [abs(x - y) for x, y in zip(sizes, r_sizes) if not np.isnan(x)]
    size_diff = max(finite, default=0.)
    nb = len(rec['batch_order'])
    assert _strings(r['lost_var_names']) == rec['batch_order']
    np.testing.assert_allclose(np.asarray(rec['lost_var']), _matrix(r['lost_var'], nb), rtol=0, atol=tol)
    lost_diff = float(np.abs(np.asarray(rec['lost_var']) - _matrix(r['lost_var'], nb)).max())
    rot_diff = float('nan')
    got = out.obsm['X_fastmnn']
    expected = _matrix(r['corrected'], got.shape[1])
    assert expected.shape == got.shape
    flips = 0
    if 'reduction' not in CASES[name]:
        genes = _strings(r['rotation_genes'])
        p_rot = out.varm['X_fastmnn_rotation'][sub.var_names.get_indexer(genes)]
        r_rot = _matrix(r['rotation'], got.shape[1])
        signs = _signs(r_rot, p_rot)
        flips = int((signs < 0).sum())
        np.testing.assert_allclose(p_rot, r_rot * signs, rtol=0, atol=tol)
        rot_diff = float(np.abs(p_rot - r_rot * signs).max())
        expected = expected * signs
        if CASES[name].get('get_variance'):
            np.testing.assert_allclose(rec['var_explained'], r['var_explained'], rtol=1e-12, atol=0)
            np.testing.assert_allclose(rec['var_total'], r['var_total'], rtol=1e-12, atol=0)
    diff = float(np.abs(got - expected).max())
    assert diff <= tol, diff
    return dict(flips=flips, corrected=diff, rotation=rot_diff, lost_var=lost_diff, batch_size=size_diff)


def _same_pairs(x, y):
    return len(x['pairs']) == len(y['pairs']) and all(
        np.array_equal(_ints(p['left']), _ints(q['left'])) and np.array_equal(_ints(p['right']), _ints(q['right']))
        for p, q in zip(x['pairs'], y['pairs']))


@pytest.mark.parametrize('name', list(CASES))
def test_exact_mode_matches_batchelor(oracle, name):
    """R default KmknnParam() vs scTidy default nn_method='kmknn': pairs exact incl. order."""
    a, out = oracle
    r = out['main'][name]
    assert _strings(r['bn_classes']) == ['KmknnParam']
    stats = _check(a, name, r)
    print(f'\n{name}: sign flips={stats["flips"]} max|corrected diff|={stats["corrected"]:.3g} '
          f'max|rotation diff|={stats["rotation"]:.3g} max|lost.var diff|={stats["lost_var"]:.3g} '
          f'max|batch.size diff|={stats["batch_size"]:.3g}')
    py_warnings = _python(a, name)[3]
    r_warnings = [w for w in _strings(r['warnings'] or []) if not w.startswith(R_ONLY_WARNINGS)]
    assert py_warnings == sorted(r_warnings)


@pytest.mark.parametrize('name', list(CASES))
def test_exhaustive_matches_exhaustive_param(oracle, name):
    """R ExhaustiveParam() vs scTidy nn_method='exhaustive' (batch-9 tie rule: lower index)."""
    a, out = oracle
    ex = out['exhaustive'][name]
    assert _strings(ex['bn_classes']) == ['ExhaustiveParam']
    stats = _check(a, name, ex, nn_method='exhaustive')
    km = out['main'][name]
    same = _same_pairs(km, ex)
    gap = float(np.abs(_matrix(km['corrected']) - _matrix(ex['corrected'])).max())
    print(f'\n{name}: scTidy exhaustive vs R ExhaustiveParam max|corrected diff|={stats["corrected"]:.3g}; '
          f'R KmknnParam vs ExhaustiveParam pairs identical={same}, max|corrected diff|={gap:.3g}')
    if name not in TIE_CASES:
        # Without exact ties the neighbour search method cannot change the result.
        assert same and gap <= 1e-10
        p_km, p_ex = _python(a, name)[2], _python(a, name, 'exhaustive')[2]
        assert [m['pairs_left'] for m in p_km['merges'].values()] == \
            [m['pairs_left'] for m in p_ex['merges'].values()]
        assert [m['pairs_right'] for m in p_km['merges'].values()] == \
            [m['pairs_right'] for m in p_ex['merges'].values()]


@pytest.mark.parametrize('name', TIE_CASES)
def test_tie_fixtures_exercise_ties(oracle, name):
    """Tie fixtures have exactly tied distances in both the MNN search and the
    tricube step. On the grids (distinct points at equal distance) the R tie
    order matters: KmknnParam and ExhaustiveParam give different pairs and
    corrections, and scTidy matches each. Exact duplicates alone do not
    discriminate: identical rows share a k-means cluster and distance to centroid,
    so KMKNN also orders them by input index."""
    a, out = oracle
    km, ex = out['main'][name], out['exhaustive'][name]
    ties = _python(a, name)[4]
    gap = float(np.abs(_matrix(km['corrected']) - _matrix(ex['corrected'])).max())
    same = _same_pairs(km, ex)
    print(f'\n{name}: tied query rows {ties}; R KmknnParam vs ExhaustiveParam pairs identical={same}, '
          f'max|corrected diff|={gap:.3g}')
    assert ties['find_mutual_nns'] > 0 and ties['tricube_weighted_correction'] > 0
    assert _ties_in_input(a, name)
    if name in DUPLICATE_ONLY:
        assert same and gap == 0
    else:
        assert not same and gap > 1e-3


def _ties_in_input(a, name):
    case = CASES[name]
    sub = _subset(a, case)
    x = sub.obsm['X_' + case['reduction']] if 'reduction' in case else sub.X
    return len(np.unique(np.asarray(x), axis=0)) < 0.8 * len(x)     # many duplicated rows


@pytest.mark.parametrize('name', FASTMNN)
def test_deferred_only_changes_pca_engine(oracle, name):
    a, out = oracle
    _check(a, name, out['deferred_false'][name])
    m, f = out['main'][name], out['deferred_false'][name]
    gap = np.abs(_matrix(m['corrected']) - _matrix(f['corrected'])).max()
    print(f'\n{name}: R deferred=TRUE vs FALSE max|corrected diff|={gap:.3g}')
    assert gap <= 1e-10


def test_exact_mode_was_forced(oracle):
    counts = oracle[1]['counts_exact']
    # main (KmknnParam) + exhaustive + deferred_false per fastMNN case; reducedMNN has no SVD.
    assert counts['irlba'] == 0 and counts['exact'] == 3 * len(FASTMNN)
    assert oracle[1]['versions']['batchelor'] == '1.30.0'
    assert oracle[1]['versions']['BiocNeighbors'] == '2.8.0'


def test_min_batch_skip_skips_one_merge(oracle):
    rec = _python(oracle[0], SKIP_THRESHOLD_CASE)[2]
    assert [rec['merges'][k]['skipped'] for k in ('1', '2')] == [True, False]


def test_r_default_mode_gap_is_reported(oracle):
    a, out = oracle
    assert out['counts_all']['irlba'] == len(DEFAULT_GAP_CASES)
    for name in DEFAULT_GAP_CASES:
        r = out['irlba'][name]
        sub, res, rec = _python(a, name)[:3]
        genes = _strings(r['rotation_genes'])
        p_rot = res.varm['X_fastmnn_rotation'][sub.var_names.get_indexer(genes)]
        r_rot = _matrix(r['rotation'], p_rot.shape[1])
        signs = _signs(r_rot, p_rot)
        got = res.obsm['X_fastmnn']
        expected = _matrix(r['corrected'], got.shape[1]) * signs
        jac = []
        for i, rp in enumerate(r['pairs'], 1):
            m = rec['merges'][str(i)]
            mine = set(zip(np.asarray(m['pairs_left']) + 1, np.asarray(m['pairs_right']) + 1))
            theirs = set(zip(_ints(rp['left']), _ints(rp['right'])))
            jac.append(len(mine & theirs) / len(mine | theirs))
        rot = float(np.abs(p_rot - r_rot * signs).max())
        diff = float(np.abs(got - expected).max())
        print(f'\nR default IrlbaParam vs scTidy exact, {name}: pair Jaccard per merge={np.round(jac, 4).tolist()} '
              f'max|rotation diff|={rot:.3g} max|corrected diff|={diff:.3g} '
              f'(relative {diff / np.abs(expected).max():.3g})')
        assert all(0 < j <= 1 for j in jac)
