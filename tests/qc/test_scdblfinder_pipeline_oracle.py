"""Pipeline-stage oracle: Python stages driven by scDblFinder 1.28.0 intermediates.

Fixtures come from benchmarks/scdblfinder/stage-oracle/exporter_pipeline.R: one
native random-mode scDblFinder() run (clusters=NULL, dbr=0.1, 3 iterations) on a
fixed synthetic matrix, instrumented with in-memory trace(). Each test feeds
the Python stage the SAME input R used and compares outputs:

  * selFeatures (random and explicit clusters): identical ordered features;
  * logNormCounts, lsizes/nfeatures/nAbove2, cxds2: numeric identity;
  * .evaluateKNN on R's PCA: kNN features (exact search on both sides);
  * calculatePCA: per-component correlation (irlba vs ARPACK, not bitwise);
  * every training iteration: corrected rate, dbr.sd, importance decay,
    initial score and the exact excluded training set given R's scores and
    R's threshold; the Python threshold (R optimize()/Brent port) equals R's
    bitwise on R's scores;
  * the final threshold step on R's final scores and training mask.

The export stops when an iteration excludes nothing or the training fallback
warning fires, so the fixture always exercises the exclusion branch.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sctidy.qc import _scdblfinder as sdf

FIX = Path(__file__).resolve().parents[1] / 'fixtures' / 'scdblfinder' / 'stage-oracle' / 'fixture'
ORACLE = FIX / 'pipeline_oracle.json'
pytestmark = pytest.mark.skipif(not ORACLE.exists(), reason='pipeline oracle fixture not generated')
UNIDENTIFIABLE_RANDOM = .2  # scDblFinder: unident.th = 0.2 when clusters is NULL


@pytest.fixture(scope='module')
def oracle():
    o = json.loads(ORACLE.read_text())
    assert o['scDblFinder_version'] == '1.28.0'
    assert o['warnings'] == []
    counts = pd.read_csv(FIX / 'pipeline_counts.csv.gz', index_col=0)
    art = pd.read_csv(FIX / 'pipeline_artificial.csv.gz', index_col=0)
    table = pd.read_csv(FIX / 'pipeline_table.csv.gz', index_col=0)
    knn = pd.read_csv(FIX / 'pipeline_knn.csv.gz', index_col=0)
    pca = pd.read_csv(FIX / 'pipeline_pca.csv.gz', index_col=0)
    trip = pd.read_csv(FIX / 'pipeline_lognorm.csv.gz')
    x = sparse.csr_matrix(counts.to_numpy().T.astype(float))        # cells x genes
    features = list(art.index)
    cols = counts.index.get_indexer(features)
    merged = sparse.vstack([x[:, cols], sparse.csr_matrix(art.to_numpy().T.astype(float))], format='csr')
    lognorm = sparse.coo_matrix((trip['x'].to_numpy(float), (trip['j'], trip['i'])), shape=merged.shape).tocsr()
    return dict(o=o, counts=counts, x=x, merged=merged, table=table, knn=knn,
                pca=pca.loc[table.index].to_numpy(float), lognorm=lognorm, nreal=int(o['nreal']))


def test_feature_selection_matches_r(oracle):
    o, genes = oracle['o'], oracle['counts'].index
    random = genes[sdf._select_features(oracle['x'], o['nfeatures'])].tolist()
    assert random == o['sel_random'] == o['features_used']
    clusters = np.asarray(o['clusters'])
    clustered = genes[sdf._select_features(oracle['x'], o['nfeatures'], clusters)].tolist()
    assert clustered == o['sel_cluster']


def test_lognorm_and_cell_metrics_match_r(oracle):
    merged, table = oracle['merged'], oracle['table']
    z = sdf._pca_normalize(merged)
    diff = abs(z - oracle['lognorm'])
    assert diff.max() <= 1e-12 * max(1., abs(oracle['lognorm']).max())
    assert z.nnz == oracle['lognorm'].nnz
    np.testing.assert_array_equal(np.asarray(merged.sum(axis=1)).ravel(), table['lsizes'])
    np.testing.assert_array_equal(np.diff(merged.indptr), table['nfeatures'])
    np.testing.assert_array_equal(np.asarray((merged > 2).sum(axis=1)).ravel(), table['nAbove2'])
    np.testing.assert_allclose(sdf._cxds(merged, oracle['nreal']), table['cxds_score'], rtol=1e-9, atol=1e-9)


def test_knn_features_on_r_pca_match_r(oracle):
    o, knn = oracle['o'], oracle['knn']
    features, ks = sdf._knn_features(oracle['pca'], oracle['nreal'], 1)
    assert ks == o['k']
    expected = knn[['weighted', 'distanceToNearestReal'] + [f'ratio.k{k}' for k in ks]].to_numpy(float)
    np.testing.assert_allclose(features, expected, rtol=1e-10, atol=1e-12)


def test_pca_scores_track_r_irlba(oracle):
    pcs, rank = sdf._pca_scores(oracle['lognorm'], oracle['o']['dims'], 0)
    assert rank == oracle['o']['dims']
    r = oracle['pca']
    corr = [abs(np.corrcoef(pcs[:, j], r[:, j])[0, 1]) for j in range(10)]
    assert min(corr) >= .999, corr


def _r_cost(score, nreal, include, dbr, sd, stringency, importance, th):
    """R .optimThreshold totfn (single cluster, eFN = 0)."""
    expected = np.array([max(0., dbr - sd), min(1., dbr + sd)]) * nreal + 1
    x = 1 + int((score[:nreal] >= th).sum())
    dev = 0. if expected.min() < x < expected.max() else float(np.min(abs(x - expected) / expected))
    fnr = float((score[nreal:] < th).mean())
    real_inc = include[:nreal]
    fpr = float((score[:nreal][real_inc] >= th).mean()) if real_inc.any() else 0.
    return importance * dev**2 + 2 * (1 - stringency) * fnr + 2 * stringency * fpr


@pytest.mark.parametrize('iteration', [0, 1, 2])
def test_training_iteration_matches_r(oracle, iteration):
    o, nreal, table, knn = oracle['o'], oracle['nreal'], oracle['table'], oracle['knn']
    it, thr = o['iterations'][iteration], o['thresholds'][iteration]
    score = np.asarray(it['start_score'], float)
    raw = float(o['dbr'])
    importance = .5 ** iteration
    assert it['dbr_importance'] == thr['dbr_importance'] == importance
    assert thr['stringency'] == .7
    assert thr['dbr_sd'] == pytest.approx(sdf.SD_RATE_FRACTION * raw + .025, abs=1e-15)
    assert (it['nrounds'], it['eta'], it['subsample'], it['max_depth']) == (.25, .3, .75, 4)
    if iteration == 0:
        ratio = knn[f"ratio.k{o['k'][-1]}"].to_numpy(float)
        start = (table['cxds_score'].to_numpy(float) + ratio / ratio.max()) / 2
        np.testing.assert_allclose(score, start, rtol=1e-12, atol=1e-15)
    corrected, _ = sdf._corrected_rate(raw, artificial_scores=score[nreal:], n_real=nreal)
    assert corrected == pytest.approx(thr['dbr'], rel=1e-12)
    # Exact excluded training set given R's scores and R's (Brent) threshold.
    real_x, art_x = sdf._training_exclusions(score, nreal, thr['threshold'], importance, UNIDENTIFIABLE_RANDOM)
    excluded = set(table.index[np.r_[real_x, art_x]])
    assert excluded == set(table.index) - set(it['train_rows'])
    assert excluded
    # R optimize()/Brent port: R's threshold bitwise, from R's corrected rate and from Python's.
    include = np.asarray(thr['include'], bool)
    th, diag = sdf._threshold(score, nreal, corrected, include, importance, .7, raw_rate=raw, strict=True)
    th_r, _ = sdf._threshold(score, nreal, thr['dbr'], include, importance, .7, raw_rate=raw, strict=True)
    assert th == th_r == thr['threshold']
    sd = sdf.SD_RATE_FRACTION * raw + .025
    assert diag['cost'] == pytest.approx(_r_cost(score, nreal, include, corrected, sd, .7, importance, th), abs=1e-12)


def test_final_threshold_matches_r(oracle):
    o, nreal, table = oracle['o'], oracle['nreal'], oracle['table']
    thr = o['thresholds'][-1]
    score = table['score'].to_numpy(float)
    np.testing.assert_allclose(thr['score'], score, rtol=0, atol=1e-15)  # JSON vs %.17g CSV: <= 1 ulp
    assert (thr['stringency'], thr['dbr_importance']) == (.5, 1)
    include = np.asarray(thr['include'], bool)
    # The final mask drops the last iteration's exclusions.
    np.testing.assert_array_equal(include, table.index.isin(o['iterations'][-1]['train_rows']))
    raw = float(o['dbr'])
    corrected, _ = sdf._corrected_rate(raw, artificial_scores=score[nreal:], n_real=nreal)
    assert corrected == pytest.approx(thr['dbr'], rel=1e-12)
    th, diag = sdf._threshold(score, nreal, corrected, include, raw_rate=raw)
    th_r, _ = sdf._threshold(score, nreal, thr['dbr'], include, raw_rate=raw)
    assert th == th_r == thr['threshold'] == o['threshold']  # R optimize(), bitwise
    sd = sdf.SD_RATE_FRACTION * raw + .025
    assert diag['cost'] == pytest.approx(_r_cost(score, nreal, include, corrected, sd, .5, 1., th), abs=1e-12)
    # R calls: score >= threshold.
    calls = table['class'].to_numpy()[:nreal] == 'doublet'
    np.testing.assert_array_equal(calls, score[:nreal] >= o['threshold'])


def test_python_pipeline_uses_r_training_parameters(oracle):
    pytest.importorskip('xgboost')  # optional 'doublets' extra, absent in CI
    o, nreal = oracle['o'], oracle['nreal']
    scores, th, info = sdf._score_library(oracle['x'], rate=float(o['dbr']), clusters=None,
                                          n_features=o['nfeatures'], n_components=o['dims'],
                                          n_artificial=o['artificialDoublets'], n_iterations=3,
                                          seed=0, n_jobs=1)
    assert info['reason'] == 'assessed'
    audit = info['audit']
    assert audit['training_mode'] == 'scDblFinder_1.28.0_aligned'
    assert audit['xgboost'] == dict(cv_subsample=.75, final_subsample=.75)
    for i, rec in enumerate(audit['iterations'].values()):
        assert rec['prior_importance'] == .5 ** i
        assert rec['raw_rate_sd'] == pytest.approx(sdf.SD_RATE_FRACTION * o['dbr'] + .025)
        for params in (rec['cv_params'], rec['final_fit_params']):
            assert (params['eta'], params['subsample'], params['max_depth']) == (.3, .75, 4)
    assert info['threshold_diagnostics']['sd_rate_fraction'] == sdf.SD_RATE_FRACTION
    assert info['threshold_diagnostics']['search'] == sdf.THRESHOLD_SEARCH
    # 200 real + 300 artificial columns <= 50000: R doNorm is TRUE (logNormCounts before PCA).
    assert audit['pca_processing'] == dict(doNorm=True, merged_cells=nreal + o['artificialDoublets'],
                                           max_cells=50000, rule=sdf.DONORM_RULE)
    assert scores.shape == (nreal,) and np.isfinite(scores).all()
