"""R stats dist/hclust/cutree oracle for the private _r_hclust port.

Covers every dist method x every hclust method on continuous data and on
tie-heavy integer/binary/duplicate-row data, where merge choice and leaf order
depend on R's first-minimum NN-list rules. Synthetic data only.
"""
from tests import _paths
import json
import os
import subprocess

import numpy as np
import pytest

from sctidy._r.hclust import DIST_METHODS, HCLUST_METHODS, r_cutree, r_dist, r_hclust

R = _paths.RSCRIPT
pytestmark = pytest.mark.skipif(not os.path.exists(R), reason='reference Rscript missing')


def datasets():
    rng = np.random.default_rng(11)
    dup = rng.normal(size=(9, 4))
    dup = np.r_[dup, dup[[0, 3, 3]]]
    return {'continuous': rng.normal(size=(14, 5)),
            'integer_ties': rng.integers(0, 3, (16, 3)).astype(float),
            'binary': rng.integers(0, 2, (12, 6)).astype(float),
            'duplicates': dup,
            'two': np.array([[0., 1.], [2., 3.]])}


R_SCRIPT = r'''
args <- commandArgs(TRUE)
dm <- c("euclidean", "maximum", "manhattan", "canberra", "binary", "minkowski")
hm <- c("ward.D", "single", "complete", "average", "mcquitty", "median", "centroid", "ward.D2")
out <- list()
for (f in args) {
  x <- as.matrix(read.csv(f, header = FALSE))
  for (d in dm) {
    dd <- dist(x, method = d, p = 3)
    if (any(!is.finite(dd))) next
    key <- paste(basename(f), d, sep = "|")
    out[[paste0(key, "|dist")]] <- sprintf("%.17g", as.vector(as.matrix(dd)))
    for (h in hm) {
      tr <- hclust(dd, method = h)
      cuts <- lapply(seq_len(nrow(x)), function(k) as.integer(cutree(tr, k = k)))
      out[[paste(key, h, sep = "|")]] <- list(merge = tr$merge, height = sprintf("%.17g", tr$height),
                                              order = tr$order, cuts = cuts)
    }
  }
}
writeLines(jsonlite::toJSON(out), "out.json")
'''


@pytest.fixture(scope='module')
def oracle(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('hclust')
    files = []
    for name, x in datasets().items():
        np.savetxt(tmp / f'{name}.csv', x, delimiter=',', fmt='%.17g')
        files.append(f'{name}.csv')
    (tmp / 'oracle.R').write_text(R_SCRIPT)
    run = subprocess.run([R, '--vanilla', 'oracle.R', *files], cwd=tmp, capture_output=True, text=True,
                         timeout=300)
    assert run.returncode == 0, run.stderr[-3000:]
    return json.loads((tmp / 'out.json').read_text())


CASES = [(n, d, h) for n in datasets() for d in DIST_METHODS for h in HCLUST_METHODS]


@pytest.mark.parametrize('name,dist_method,method', CASES)
def test_hclust_matches_r(oracle, name, dist_method, method):
    x = datasets()[name]
    key = f'{name}.csv|{dist_method}'
    if f'{key}|dist' not in oracle:          # R dist produced NA for this data
        with pytest.raises(ValueError, match='NA/NaN/Inf'):
            r_dist(x, dist_method, p=3)
        return
    dist = r_dist(x, dist_method, p=3)
    want_dist = np.array(oracle[f'{key}|dist'], dtype=float).reshape(len(x), len(x)).T
    np.testing.assert_allclose(dist, want_dist, rtol=0, atol=1e-14)
    # Feed R's own distances so the clustering check is independent of dist rounding.
    merge, height, order = r_hclust(want_dist, method)
    want = oracle[f'{key}|{method}']
    np.testing.assert_array_equal(merge, np.array(want['merge']).reshape(-1, 2))
    np.testing.assert_allclose(height, np.array(want['height'], dtype=float), rtol=1e-13, atol=1e-14)
    np.testing.assert_array_equal(order + 1, want['order'])
    for k, cut in enumerate(want['cuts'], start=1):
        np.testing.assert_array_equal(r_cutree(merge, k), cut, err_msg=f'k={k}')
    # Python's own dist must give the same tree (ties included).
    np.testing.assert_array_equal(r_hclust(dist, method)[2], order)


def test_rejects_invalid():
    with pytest.raises(ValueError, match='distance method'):
        r_dist(np.ones((3, 2)), 'cosine')
    with pytest.raises(ValueError, match='hclust method'):
        r_hclust(np.zeros((3, 3)), 'ward')
    with pytest.raises(ValueError, match='at least two'):
        r_hclust(np.zeros((1, 1)))
    with pytest.raises(ValueError, match='finite'):
        r_dist(np.array([[np.nan, 1.], [0., 1.]]))


NA_SCRIPT = r'''
x <- as.matrix(read.csv("na.csv", header = FALSE))
out <- list()
for (d in c("euclidean", "maximum", "manhattan", "minkowski"))
  out[[d]] <- sprintf("%.17g", as.vector(as.matrix(dist(x, method = d, p = 3))))
writeLines(jsonlite::toJSON(out), "na.json")
'''


def test_dist_na_rule_matches_r(tmp_path):
    # R dist NA rule: skip NA columns per pair, rescale sums by count/ncol, maximum unscaled.
    rng = np.random.default_rng(5)
    x = np.round(rng.uniform(size=(9, 6)), 1)
    x[rng.uniform(size=x.shape) < .25] = np.nan
    x[0] = [np.nan, .2, .3, np.nan, .5, .6]
    np.savetxt(tmp_path / 'na.csv', x, delimiter=',', fmt='%.17g')
    (tmp_path / 'na.R').write_text(NA_SCRIPT)
    run = subprocess.run([R, '--vanilla', 'na.R'], cwd=tmp_path, capture_output=True, text=True, timeout=300)
    assert run.returncode == 0, run.stderr[-3000:]
    want = json.loads((tmp_path / 'na.json').read_text())
    for method, values in want.items():
        got = r_dist(x, method, p=3, allow_na=True)
        ref = np.array(values, dtype=float).reshape(len(x), len(x)).T
        if method == 'minkowski':      # pow() rounding, same bound as the finite oracle above
            np.testing.assert_allclose(got, ref, rtol=0, atol=1e-14)
        else:                          # bitwise R arithmetic
            np.testing.assert_array_equal(got, ref, err_msg=method)
    finite = np.nan_to_num(x, nan=.5)
    np.testing.assert_array_equal(r_dist(finite, 'euclidean', allow_na=True), r_dist(finite, 'euclidean'))


def test_dist_na_rule_rejects_undefined():
    with pytest.raises(ValueError, match='NA/NaN/Inf'):
        r_dist(np.array([[np.nan, 1.], [1., np.nan]]), 'euclidean', allow_na=True)
    with pytest.raises(ValueError, match='allow_na supports only'):
        r_dist(np.array([[np.nan, 1.], [1., 2.]]), 'canberra', allow_na=True)
