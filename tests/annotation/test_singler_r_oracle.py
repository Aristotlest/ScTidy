"""Live R oracle: SingleR 2.16.0 ``SingleR()`` versus ``sctidy.annotation.singler.run_singler``.

Fixed-seed synthetic log-expression only. The R side runs the real
``SingleR(test, ref, labels, de.method = "classic", ...)`` on dense matrices
(``LC_COLLATE=C``) and, in one case, on ``dgCMatrix`` inputs, which singlepp
scores with an algebraically equal but differently rounded sparse formula.
Discrete outputs (markers per label pair, labels, pruned labels, cluster
names) must match exactly; dense scores and ``delta.next`` are bit-identical,
the sparse case agrees to 1e-13 absolute (see docs/SINGLER.md).
"""
from tests import _paths
import json
import os
import subprocess

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from sctidy.annotation.singler import run_singler

R = _paths.RSCRIPT
R_ENV = _paths.r_env()
pytestmark = pytest.mark.skipif(not os.path.exists(R), reason='reference Rscript missing')

LABELS = ['B cell', 'CD4 T', 'CD8 T', 'Mono', 'NK', 'pDC', 'rare']
SIZES = [30, 25, 20, 15, 12, 3, 1]
G, NQ, NOISE = 300, 80, 10

CASES = {
    'default': dict(data='cont'),
    'de_n': dict(data='cont', de_n=7),
    'no_fine_tune': dict(data='cont', fine_tune=False),
    'clusters': dict(data='cont', clusters='chr'),
    'clusters_factor': dict(data='cont', clusters='factor', de_n=12),
    'ties': dict(data='ties'),
    'ties_multiround': dict(data='ties', tune_thresh=0.3, quantile=0.55),
    'quantile_one': dict(data='cont', quantile=1.0, de_n=3),
    'quantile_zero': dict(data='ties', quantile=0.0, de_n=25),
    'missing_and_gene_order': dict(data='messy'),
    'de_n_zero': dict(data='cont', de_n=0),
    'one_label': dict(data='one'),
    'sparse_input': dict(data='ties', sparse=True),
}
PRUNE_EXPECTED = {'default', 'ties'}


def _datasets():
    rng = np.random.default_rng(20261129)
    labels = np.repeat(LABELS, SIZES)
    profile = rng.gamma(0.6, 1.0, size=(len(LABELS), G))
    profile[:, :40] = rng.gamma(0.6, 1.0, size=(1, 40))          # shared, uninformative genes
    code = np.repeat(np.arange(len(LABELS)), SIZES)
    qcode = rng.integers(0, len(LABELS) - 2, NQ - NOISE)
    counts_r = rng.poisson(profile[code] * 4)
    counts_q = np.vstack([rng.poisson(profile[qcode] * 4),
                          rng.poisson(np.full((NOISE, G), profile.mean()) * 4)])
    genes = [f'gene{i:03d}' for i in range(G)]
    rcells = [f'r{i}' for i in range(len(labels))]
    qcells = [f'q{i}' for i in range(NQ)]
    jitter_r = rng.normal(0, 0.05, counts_r.shape)
    jitter_q = rng.normal(0, 0.05, counts_q.shape)
    out = {}
    out['cont'] = (np.log1p(counts_r) + jitter_r, np.log1p(counts_q) + jitter_q, genes, genes, labels)
    out['ties'] = (np.log1p(counts_r), np.log1p(counts_q), genes, genes, labels)
    # Reference: one gene with NaN, extra genes; labels with missing values. Query:
    # genes absent from the reference and a shuffled gene order.
    r_m = np.hstack([out['cont'][0], rng.normal(1, 1, (len(labels), 5))])
    r_m[4, 10] = np.nan
    r_genes = genes + [f'refonly{i}' for i in range(5)]
    q_m = np.hstack([out['cont'][1], rng.normal(1, 1, (NQ, 4))])
    q_genes = genes + [f'queryonly{i}' for i in range(4)]
    perm = rng.permutation(len(q_genes))
    lab = labels.astype(object).copy()
    lab[[0, 31, 57]] = None
    out['messy'] = (r_m, q_m[:, perm], r_genes, [q_genes[i] for i in perm], lab)
    one = labels == 'CD4 T'
    out['one'] = (out['cont'][0][one], out['cont'][1], genes, genes, labels[one])
    clusters = np.array([f'k{(i * 7) % 9}' for i in range(NQ)])
    return out, rcells, qcells, clusters


def _adata(x, genes, cells, obs=None):
    return ad.AnnData(np.asarray(x, dtype=float), obs=pd.DataFrame(obs or {}, index=cells),
                      var=pd.DataFrame(index=genes))


R_SCRIPT = r'''
suppressPackageStartupMessages({library(SingleR); library(Matrix); library(jsonlite)})
invisible(Sys.setlocale("LC_COLLATE", "C"))
cfg <- fromJSON("config.json", simplifyVector = FALSE)
rd <- function(f) as.matrix(read.csv(f, row.names = 1, check.names = FALSE))
fmt <- function(x) sprintf("%.17g", x)
out <- list()
for (cc in cfg) {
  ref <- rd(cc$ref); test <- rd(cc$test)
  labels <- read.csv(cc$labels, check.names = FALSE, na.strings = "NA_LABEL")$label
  if (isTRUE(cc$sparse)) { ref <- as(ref, "CsparseMatrix"); test <- as(test, "CsparseMatrix") }
  clusters <- NULL
  if (!is.null(cc$clusters)) {
    clusters <- unlist(cc$clusters)
    if (!is.null(cc$cluster_levels)) clusters <- factor(clusters, levels = unlist(cc$cluster_levels))
  }
  de.n <- if (is.null(cc$de_n)) NULL else as.integer(cc$de_n)
  r <- SingleR(test, ref, labels = labels, de.method = "classic", de.n = de.n,
               quantile = cc$quantile, fine.tune = cc$fine_tune, tune.thresh = cc$tune_thresh,
               prune = TRUE, clusters = clusters)
  s <- r$scores
  writeLines(c(paste(dim(s), collapse = " "), fmt(as.vector(t(s)))), paste0(cc$name, "_scores.txt"))
  writeLines(fmt(r$delta.next), paste0(cc$name, "_delta.txt"))
  out[[cc$name]] <- list(rows = rownames(r), cols = colnames(s), labels = r$labels,
                         pruned = ifelse(is.na(r$pruned.labels), "<NA>", r$pruned.labels),
                         de = metadata(r)$de.genes, common = metadata(r)$common.genes)
}
out$version <- as.character(packageVersion("SingleR"))
writeLines(toJSON(out, auto_unbox = TRUE, digits = NA, null = "null"), "out.json")
'''


@pytest.fixture(scope='module')
def oracle(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('singler')
    data, rcells, qcells, clusters = _datasets()
    for name, (rx, qx, rg, qg, lab) in data.items():
        rc = rcells[:len(lab)]
        pd.DataFrame(rx.T, index=rg, columns=rc).to_csv(tmp / f'ref_{name}.csv', float_format='%.17g')
        pd.DataFrame(qx.T, index=qg, columns=qcells).to_csv(tmp / f'test_{name}.csv', float_format='%.17g')
        pd.DataFrame({'label': ['NA_LABEL' if x is None else x for x in lab]}).to_csv(
            tmp / f'labels_{name}.csv', index=False)
    config = []
    for name, case in CASES.items():
        c = dict(name=name, ref=f'ref_{case["data"]}.csv', test=f'test_{case["data"]}.csv',
                 labels=f'labels_{case["data"]}.csv', quantile=case.get('quantile', 0.8),
                 fine_tune=case.get('fine_tune', True), tune_thresh=case.get('tune_thresh', 0.05),
                 sparse=case.get('sparse', False))
        if case.get('de_n') is not None:
            c['de_n'] = case['de_n']
        if case.get('clusters'):
            c['clusters'] = list(clusters)
            if case['clusters'] == 'factor':
                c['cluster_levels'] = _factor_levels()
        config.append(c)
    (tmp / 'config.json').write_text(json.dumps(config))
    (tmp / 'oracle.R').write_text(R_SCRIPT)
    run = subprocess.run([R, '--vanilla', 'oracle.R'], cwd=tmp, env=R_ENV, capture_output=True,
                         text=True, timeout=1200)
    assert run.returncode == 0, run.stderr[-4000:]
    return data, rcells, qcells, clusters, tmp, json.loads((tmp / 'out.json').read_text())


def _factor_levels():
    # Non-sorted level order with one unused level, which R drops.
    return ['k8', 'k3', 'unused', 'k0', 'k5', 'k1', 'k6', 'k2', 'k7', 'k4']


def _strings(value):
    if value is None:
        return []
    return [value] if isinstance(value, str) else list(value)


def _python(oracle, name):
    data, rcells, qcells, clusters, _, _ = oracle
    case = CASES[name]
    rx, qx, rg, qg, lab = data[case['data']]
    ref = _adata(rx, rg, rcells[:len(lab)], {'cell_type': list(lab)})
    obs = None
    if case.get('clusters') == 'chr':
        obs = {'cluster': list(clusters)}
    elif case.get('clusters') == 'factor':
        obs = {'cluster': pd.Categorical(clusters, categories=_factor_levels())}
    query = _adata(qx, qg, qcells, obs)
    if case.get('sparse'):
        from scipy import sparse
        ref.layers['logcounts'] = sparse.csr_matrix(ref.X)
        query.layers['logcounts'] = sparse.csr_matrix(query.X)
    src = 'layer:logcounts' if case.get('sparse') else 'X'
    return run_singler(query, ref, label_column='cell_type', source=src, reference_source=src,
                       groupby='cluster' if case.get('clusters') else None, de_n=case.get('de_n'),
                       quantile=case.get('quantile', 0.8), fine_tune=case.get('fine_tune', True),
                       tune_threshold=case.get('tune_thresh', 0.05), return_type='both')


def _r_numbers(tmp, name):
    lines = (tmp / f'{name}_scores.txt').read_text().split()
    n, L = int(lines[0]), int(lines[1])
    scores = np.array([float(x) for x in lines[2:]]).reshape(n, L)
    delta = np.array([float(x) for x in (tmp / f'{name}_delta.txt').read_text().split()])
    return scores, delta


def _rel(a, b):
    both = np.isnan(a) & np.isnan(b)
    assert np.array_equal(np.isnan(a), np.isnan(b))
    d = np.abs(a - b)[~both]
    return float((d / np.maximum(np.abs(b[~both]), 1e-300)).max()) if d.size else 0.0, \
        float(d.max()) if d.size else 0.0


@pytest.mark.parametrize('name', list(CASES))
def test_singler_matches_r(oracle, name):
    tmp, out = oracle[4], oracle[5]
    r = out[name]
    result = _python(oracle, name)
    pred = result['predictions']
    record = result['query'].uns['sctidy']['annotation']['run_singler']['singler']
    assert list(pred.index) == _strings(r['rows'])
    assert record['label_order'] == _strings(r['cols'])
    # Markers per label pair: exact sets and order.
    markers = record['markers']
    for lab, versus in r['de'].items():
        for other, genes in versus.items():
            mine = markers[(markers.label == lab) & (markers.versus == other)].sort_values('rank').gene.tolist()
            assert mine == _strings(genes), (lab, other)
    assert record['marker_genes'] == _strings(r['common'])
    assert pred['labels'].astype(str).tolist() == _strings(r['labels'])
    pruned = pred['pruned_labels'].astype(object).where(pred['pruned_labels'].notna(), '<NA>').tolist()
    assert pruned == _strings(r['pruned'])
    scores, delta = _r_numbers(tmp, name)
    mine = pred[[f'scores.{c}' for c in record['label_order']]].to_numpy()
    rel_s, abs_s = _rel(mine, scores)
    rel_d, abs_d = _rel(pred['delta_next'].to_numpy(), delta)
    if CASES[name].get('sparse'):
        # Scores are correlations in [-1, 1]; singlepp's sparse L2 formula rounds
        # differently, so compare absolutely (relative error is unbounded near 0).
        assert abs_s <= 1e-13 and abs_d <= 1e-13, (abs_s, abs_d)
    else:
        # Dense input: the same operations in the same order give identical bits.
        assert abs_s == 0.0 and abs_d == 0.0, (rel_s, abs_s, rel_d, abs_d)
    if name in PRUNE_EXPECTED:
        assert '<NA>' in pruned
    # obs/obsm attach the per-cell (or per-cluster) result.
    q = result['query']
    if CASES[name].get('clusters'):
        assert len(set(_strings(r['rows']))) == len(_strings(r['rows']))
        cl = q.obs['cluster'].astype(str)
        assert (q.obs['singler_labels'].astype(str).to_numpy() ==
                pred.loc[cl, 'labels'].astype(str).to_numpy()).all()
    else:
        np.testing.assert_array_equal(q.obsm['singler_scores'].to_numpy(), mine)


def test_oracle_versions(oracle):
    assert oracle[5]['version'] == '2.16.0'


DEFAULT_NUMBER_R = r'''
suppressPackageStartupMessages(library(SingleR))
set.seed(11)
res <- integer()
for (L in 1:14) {
  ref <- matrix(rnorm(900 * L * 2), 900, L * 2, dimnames = list(paste0("g", 1:900), NULL))
  m <- getClassicMarkers(ref, labels = rep(paste0("L", 1:L), each = 2))
  res[L] <- if (L == 1) 0L else max(lengths(m[[1]]))
}
writeLines(as.character(res), "default_number.txt")
'''


def test_default_number_matches_r(tmp_path):
    from sctidy.annotation._singler_core import default_number
    (tmp_path / 'dn.R').write_text(DEFAULT_NUMBER_R)
    run = subprocess.run([R, '--vanilla', 'dn.R'], cwd=tmp_path, env=R_ENV, capture_output=True,
                         text=True, timeout=600)
    assert run.returncode == 0, run.stderr[-4000:]
    got = [int(x) for x in (tmp_path / 'default_number.txt').read_text().split()]
    assert got[0] == 0
    # With 900 random genes every pair has far more than default_number positive deltas.
    assert got[1:] == [default_number(L) for L in range(2, 15)]
