"""Component oracle for the BiocNeighbors 2.8.0 ``KmknnParam()`` port.

* ``std::mt19937_64``: the C++ standard's check value (10000th output of a
  default-seeded engine).
* libstdc++ ``std::nth_element`` port: partition invariant.
* R ``buildIndex(x, KmknnParam())`` + ``saveIndex()``: k-means centres, cluster
  sizes, offsets, observation order and distances to centroids, bit-exact.
* R ``queryKNN`` / ``findKNN`` on the KMKNN index: indices (order included) and
  distances bit-exact for several k, on fixtures with exact ties (grid,
  duplicated rows, all-identical rows, a 1-D lattice) and edge cases (1-3 rows).
* numba kernels vs plain Python (``NUMBA_DISABLE_JIT=1``): identical results.
Synthetic data only.
"""
from tests import _paths
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from sctidy._r import knncolle_kmknn as km
from sctidy._r.mt19937_64 import MT19937_64, standard_uniform

R = _paths.RSCRIPT
R_ENV = _paths.r_env()
needs_r = pytest.mark.skipif(not os.path.exists(R), reason='reference Rscript missing')


def _fixtures():
    rng = np.random.default_rng(20261129)
    return {
        'gauss': rng.normal(size=(300, 5)),
        'gauss_wide': rng.normal(size=(1200, 30)),
        'grid3': np.round(rng.normal(size=(400, 3)) * 2) / 2,
        'grid2_coarse': np.round(rng.normal(size=(500, 2)) * 1.5),
        'dup_rows': np.repeat(rng.normal(size=(30, 4)), 7, axis=0)[rng.permutation(210)],
        'dup_many': np.repeat(rng.normal(size=(5, 3)), 40, axis=0)[rng.permutation(200)],
        'all_identical': np.tile(rng.normal(size=(1, 3)), (9, 1)),
        'lattice_1d': np.c_[np.arange(50.), np.zeros(50)],
        'one': rng.normal(size=(1, 3)),
        'two': rng.normal(size=(2, 3)),
        'three': rng.normal(size=(3, 3)),
    }


def _queries(x, rng):
    # Data rows themselves (zero distances, duplicates) plus off-grid/on-grid points.
    return np.vstack([x[:min(len(x), 60)], np.round(rng.normal(size=(20, x.shape[1])) * 2) / 2,
                      rng.normal(size=(10, x.shape[1]))])


def _ks(n):
    return sorted({1, min(3, n), min(10, n), n})


R_SCRIPT = r'''
suppressPackageStartupMessages(library(BiocNeighbors))
stopifnot(as.character(packageVersion("BiocNeighbors")) == "2.8.0")
cfg <- jsonlite::fromJSON("cases.json", simplifyVector = FALSE)
for (cc in cfg) {
  x <- matrix(readBin(paste0("x_", cc$name), "double", n = cc$n * cc$p, endian = "little"), cc$n, cc$p)
  q <- matrix(readBin(paste0("q_", cc$name), "double", n = cc$nq * cc$p, endian = "little"), cc$nq, cc$p)
  idx <- buildIndex(x, BNPARAM = KmknnParam())
  out <- file.path(getwd(), paste0("idx_", cc$name)); dir.create(out)
  saveIndex(idx, out)
  for (k in unlist(cc$ks)) {
    r <- suppressWarnings(queryKNN(idx, q, k = k))
    writeBin(as.integer(t(r$index)), file.path(out, paste0("qi_", k)), size = 4, endian = "little")
    writeBin(as.double(t(r$distance)), file.path(out, paste0("qd_", k)), endian = "little")
    if (k < cc$n) {
      f <- findKNN(idx, k = k)
      writeBin(as.integer(t(f$index)), file.path(out, paste0("fi_", k)), size = 4, endian = "little")
      writeBin(as.double(t(f$distance)), file.path(out, paste0("fd_", k)), endian = "little")
    }
  }
}
'''


@pytest.fixture(scope='module')
def oracle(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('kmknn')
    rng = np.random.default_rng(7)
    data, cfg = {}, []
    for name, x in _fixtures().items():
        q = _queries(x, rng)
        np.asfortranarray(x, dtype='<f8').T.tofile(tmp / f'x_{name}')
        np.asfortranarray(q, dtype='<f8').T.tofile(tmp / f'q_{name}')
        data[name] = (x, q)
        cfg.append(dict(name=name, n=len(x), p=x.shape[1], nq=len(q), ks=_ks(len(x))))
    (tmp / 'cases.json').write_text(json.dumps(cfg))
    (tmp / 'oracle.R').write_text(R_SCRIPT)
    run = subprocess.run([R, '--vanilla', 'oracle.R'], cwd=tmp, env=R_ENV, capture_output=True,
                         text=True, timeout=900)
    assert run.returncode == 0, run.stderr[-4000:]
    return tmp, data


def test_mt19937_64_standard_check_value():
    eng = MT19937_64()
    for _ in range(9999):
        eng()
    assert eng() == 9981545732273789042
    eng = MT19937_64(km.KMEANSPP_SEED)
    u = [standard_uniform(eng) for _ in range(1000)]
    assert all(0. <= v < 1. for v in u)


def test_nth_element_partition_invariant():
    rng = np.random.default_rng(1)
    for n in (1, 2, 3, 4, 17, 50, 300):
        for _ in range(20):
            vals = [(float(v), i) for i, v in enumerate(rng.integers(0, 6, n))]   # many ties
            nth = int(rng.integers(0, n))
            a = list(vals)
            km.nth_element(a, 0, nth, n)
            assert sorted(a) == sorted(vals)
            assert all(x <= a[nth] for x in a[:nth]) and all(a[nth] <= x for x in a[nth + 1:])


def _load(tmp, name, x):
    d = tmp / f'idx_{name}'
    nc = int(np.fromfile(d / 'NUM_CENTERS', dtype='<u8')[0])
    return dict(centers=np.fromfile(d / 'CENTERS', dtype='<f8').reshape(nc, x.shape[1]),
                sizes=np.fromfile(d / 'SIZES', dtype='<i4'), offsets=np.fromfile(d / 'OFFSETS', dtype='<i4'),
                observation_id=np.fromfile(d / 'OBSERVATION_ID', dtype='<i4'),
                new_location=np.fromfile(d / 'NEW_LOCATION', dtype='<i4'),
                dist_to_centroid=np.fromfile(d / 'DIST_TO_CENTROID', dtype='<f8'),
                data=np.fromfile(d / 'DATA', dtype='<f8').reshape(len(x), x.shape[1]),
                num_obs=int(np.fromfile(d / 'NUM_OBS', dtype='<i4')[0]),
                num_dim=int(np.fromfile(d / 'NUM_DIM', dtype='<u8')[0]))


@needs_r
@pytest.mark.parametrize('name', list(_fixtures()))
def test_index_matches_saveindex(oracle, name):
    tmp, data = oracle
    x, _ = data[name]
    r = _load(tmp, name, x)
    idx = km.KmknnIndex(x)
    assert (r['num_obs'], r['num_dim']) == x.shape
    assert len(r['centers']) == len(idx.centers) <= int(np.ceil(np.sqrt(len(x))))
    np.testing.assert_array_equal(idx.centers, r['centers'])
    np.testing.assert_array_equal(idx.sizes, r['sizes'])
    np.testing.assert_array_equal(idx.offsets, r['offsets'])
    np.testing.assert_array_equal(idx.observation_id, r['observation_id'])
    np.testing.assert_array_equal(idx.new_location, r['new_location'])
    np.testing.assert_array_equal(idx.dist_to_centroid, r['dist_to_centroid'])
    np.testing.assert_array_equal(idx.data, r['data'])
    print(f'\n{name}: n={len(x)} centres={len(idx.centers)} sizes={idx.sizes.tolist()[:12]}...')


@needs_r
@pytest.mark.parametrize('name', list(_fixtures()))
def test_query_and_find_knn_exact(oracle, name):
    tmp, data = oracle
    x, q = data[name]
    idx = km.KmknnIndex(x)
    d = tmp / f'idx_{name}'
    tied = 0
    for k in _ks(len(x)):
        ri = np.fromfile(d / f'qi_{k}', dtype='<i4').reshape(-1, k) - 1
        rd = np.fromfile(d / f'qd_{k}', dtype='<f8').reshape(-1, k)
        pi, praw = idx.query(q, k)
        np.testing.assert_array_equal(pi, ri)
        np.testing.assert_array_equal(np.sqrt(praw), rd)
        tied += int((np.diff(rd, axis=1) == 0).any(axis=1).sum())
        # Public helper used by fastMNN: same result from a fresh index.
        qi, qd = km.query_knn(x, q, k)
        np.testing.assert_array_equal(qi, ri)
        np.testing.assert_array_equal(qd, rd)
        if k < len(x):
            fi = np.fromfile(d / f'fi_{k}', dtype='<i4').reshape(-1, k) - 1
            fd = np.fromfile(d / f'fd_{k}', dtype='<f8').reshape(-1, k)
            pi, praw = idx.find(k)
            np.testing.assert_array_equal(pi, fi)
            np.testing.assert_array_equal(np.sqrt(praw), fd)
    print(f'\n{name}: ks={_ks(len(x))} query rows with tied distances={tied}')


def test_tie_order_is_index_order_not_input_order():
    # Four identical points: ties are reported in KMKNN index order, which differs
    # from input order once k-means splits the data.
    x = _fixtures()['dup_many']
    idx = km.KmknnIndex(x)
    pi, raw = idx.query(x[:5], 40)
    assert (raw == 0).all()
    pos = idx.new_location[pi]
    assert (np.diff(pos, axis=1) > 0).all()            # ascending index position within the tie


_PURE = r'''
import sys, numpy as np
from sctidy._r import knncolle_kmknn as km
x = np.load(sys.argv[1]); idx = km.KmknnIndex(x); i, d = idx.query(x[::7], 12)
np.savez(sys.argv[2], centers=idx.centers, obs=idx.observation_id, i=i, d=d)
'''


def test_numba_equals_plain_python(tmp_path):
    rng = np.random.default_rng(3)
    x = np.vstack([np.round(rng.normal(size=(150, 3)) * 2) / 2, rng.normal(size=(60, 3))])
    np.save(tmp_path / 'x.npy', x)
    env = dict(os.environ, NUMBA_DISABLE_JIT='1', PYTHONPATH=os.pathsep.join(sys.path))
    run = subprocess.run([sys.executable, '-B', '-c', _PURE, str(tmp_path / 'x.npy'), str(tmp_path / 'pure.npz')],
                         env=env, capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stderr[-3000:]
    pure = np.load(tmp_path / 'pure.npz')
    idx = km.KmknnIndex(x)
    i, d = idx.query(x[::7], 12)
    np.testing.assert_array_equal(pure['centers'], idx.centers)
    np.testing.assert_array_equal(pure['obs'], idx.observation_id)
    np.testing.assert_array_equal(pure['i'], i)
    np.testing.assert_array_equal(pure['d'], d)
