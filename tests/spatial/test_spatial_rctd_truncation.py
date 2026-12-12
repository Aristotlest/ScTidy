"""spacexr 2.2.1 K_val truncation of regression counts > 1000 (non-bulk kernels only).

spacexr sets ``K_val <<- nrow(Q_mat) - 3`` (1000) and applies ``Y[Y > K_val] <- K_val``
in calc_Q_all and in solveIRWLS.weights when ``!bulk_mode``; bulk fit, platform
normalisation, nUMI and filters see raw counts. The installed-spacexr oracle
(Rscript, opt-in via SCTIDY_RUN_R_ORACLES=1) uses synthetic counts only.
"""
from tests import _paths
import subprocess
import tempfile
import unittest
import warnings
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from tests import r_oracle_switch
from sctidy._vendor import rctd
from sctidy._vendor.rctd import fit, likelihood
# Import before any patch so modes binds the genuine kernels, not a patched one.
from sctidy._vendor.rctd import modes  # noqa: F401
from tests.spatial.test_spatial_deconvolution import fixture, run

CAP = 1000
# Regression-gene entries above the cap in four spots (one exactly cap + 1).
HIGH = {('s0', 'g0'): 1500, ('s2', 'g16'): 1200, ('s4', 'g20'): 2600, ('s5', 'g1'): 1001}
EXCESS = sum(v - CAP for v in HIGH.values())


def high_fixture(clip=False):
    r, a = fixture()
    x = a.X.toarray()
    for (s, g), v in HIGH.items():
        x[a.obs_names.get_loc(s), a.var_names.get_loc(g)] = min(v, CAP) if clip else v
    a.X = x
    return r, a


def quiet_run(*args, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return run(*args, **kw)


def kernels(clip, calls):
    """Patch every kernel entry used by run_rctd/restricted.

    clip=True passes explicitly clipped counts to non-bulk fits/likelihoods and
    asserts the inner kernels then never see a count above the cap; bulk counts
    are passed untouched. Every call is recorded.
    """
    orig_fit, orig_lik = rctd.fit, rctd.likelihood

    def inner_lik(y, lam, sigma):
        if clip:
            assert np.max(y) <= CAP
        return orig_lik(y, lam, sigma)

    def wrap_fit(s, y, numi, **kw):
        y = np.asarray(y, dtype=float)
        calls.append(('bulk' if kw.get('bulk') else 'fit', y.copy(), numi))
        if clip and not kw.get('bulk'):
            y = np.minimum(y, CAP)
        return orig_fit(s, y, numi, **kw)

    def wrap_lik(y, lam, sigma):
        calls.append(('likelihood', np.asarray(y).copy(), None))
        return orig_lik(np.minimum(y, CAP) if clip else y, lam, sigma)

    stack = ExitStack()
    stack.enter_context(patch('sctidy._vendor.rctd.likelihood', inner_lik))
    for module in ('sctidy.spatial.deconvolution', 'sctidy._vendor.rctd.modes'):
        stack.enter_context(patch(f'{module}.fit', wrap_fit))
        stack.enter_context(patch(f'{module}.likelihood', wrap_lik))
    return stack


def assert_same(test, x, y):
    for key in ('weights', 'diagnostics', 'profiles'):
        pd.testing.assert_frame_equal(x[key], y[key], check_exact=True)
    pd.testing.assert_series_equal(x['platform'], y['platform'], check_exact=True)
    test.assertEqual(repr(x['fit']), repr(y['fit']))


class TestRCTDTruncation(unittest.TestCase):
    def test_kernels(self):
        s = np.array([[400., 10.], [300., 20.], [20., 500.], [10., 300.]])
        y = np.array([1500., 300., 2600., 1001.])
        clipped = np.minimum(y, CAP)
        for order in range(3):
            np.testing.assert_array_equal(likelihood(y, np.full(4, 700.), 21)[order],
                                          likelihood(clipped, np.full(4, 700.), 21)[order])
        a, b = fit(s, y, 2000, sigma=21), fit(s, clipped, 2000, sigma=21)
        np.testing.assert_array_equal(a[0], b[0]); self.assertEqual(a[1:], b[1:])
        # Bulk mode (spacexr bulk_mode=TRUE) is never truncated.
        bulk_raw = fit(s, y, 2000, bulk=True, iterations=100, tolerance=1e-4)[0]
        bulk_clip = fit(s, clipped, 2000, bulk=True, iterations=100, tolerance=1e-4)[0]
        self.assertGreater(np.abs(bulk_raw - bulk_clip).max(), 1e-3)

    def test_nonbulk_truncation_equals_explicit_clipping(self):
        r, a = high_fixture()
        totals = np.asarray(a.X.sum(axis=1)).ravel()
        for mode in ('full', 'doublet', 'multi'):
            raw = quiet_run(*high_fixture(), mode=mode)
            calls = []
            with kernels(True, calls):
                clipped = quiet_run(*high_fixture(), mode=mode)
            # Internal truncation == explicit clipping at every non-bulk kernel input.
            assert_same(self, raw, clipped)
            self.assertTrue(any(c[0] == 'likelihood' and c[1].max() > CAP for c in calls))
            nonbulk = [c for c in calls if c[0] == 'fit']
            self.assertTrue(any(c[1].max() > CAP for c in nonbulk))
            # Non-bulk fits receive raw (untruncated) nUMI.
            self.assertTrue({totals[a.obs_names.get_loc(s)] for s, _ in HIGH} <= {c[2] for c in nonbulk})
            # Bulk saw raw counts: exactly the excess more than a fully pre-clipped input.
            spy_full = []
            with kernels(False, spy_full):
                quiet_run(*high_fixture(clip=True), mode=mode)
            bulk_raw = [c[1] for c in calls if c[0] == 'bulk']
            bulk_clip = [c[1] for c in spy_full if c[0] == 'bulk']
            self.assertEqual((len(bulk_raw), len(bulk_clip)), (1, 1))
            self.assertEqual(bulk_raw[0].sum() - bulk_clip[0].sum(), EXCESS)
            self.assertGreater(bulk_raw[0].max(), CAP)
            full_clip = quiet_run(*high_fixture(clip=True), mode=mode)
            self.assertNotEqual(raw['fit']['bulk_weights'], full_clip['fit']['bulk_weights'])
            self.assertGreater(np.abs(raw['platform'] - full_clip['platform']).max(), 1e-6)

    def test_truncation_metadata(self):
        r, a = high_fixture()
        before = a.copy()
        z = quiet_run(r, a)
        f = z['fit']
        self.assertEqual((f['count_cap'], f['count_range']), (CAP, (0, CAP)))
        self.assertEqual((f['truncated_entries'], f['truncated_spots']), (4, 4))
        self.assertEqual(f['truncated_genes'], ['g0', 'g1', 'g16', 'g20'])
        self.assertEqual(f['high_count_entries'], 4)
        self.assertTrue((z['diagnostics']['status'] == 'fitted').all())
        np.testing.assert_array_equal(a.X, before.X)
        # Spots outside the fitted library do not count.
        r, a = high_fixture()
        a.obs.loc['s3', 'lib'] = 'other'
        a.X[a.obs_names.get_loc('s3'), a.var_names.get_loc('g5')] = 3000
        f = quiet_run(r, a)['fit']
        self.assertEqual((f['truncated_entries'], f['truncated_spots'], f['truncated_genes']),
                         (4, 4, ['g0', 'g1', 'g16', 'g20']))
        f = quiet_run(*fixture())['fit']
        self.assertEqual((f['truncated_entries'], f['truncated_spots'], f['truncated_genes']), (0, 0, []))


ORACLE_R = r'''
suppressPackageStartupMessages({library(spacexr); library(Matrix)})
p <- commandArgs(trailingOnly = TRUE)[1]
stopifnot(as.character(packageVersion('spacexr')) == '2.2.1')
r <- as.matrix(read.csv(file.path(p, 'reference.csv'), row.names = 1, check.names = FALSE))
y <- as.matrix(read.csv(file.path(p, 'spatial.csv'), row.names = 1, check.names = FALSE))
ct <- factor(read.csv(file.path(p, 'types.csv'))$type); names(ct) <- colnames(r)
ref <- Reference(as(r, 'dgCMatrix'), ct, colSums(r))
coords <- data.frame(x = seq_len(ncol(y)), y = seq_len(ncol(y)), row.names = colnames(y))
puck <- SpatialRNA(coords, as(y, 'dgCMatrix'), colSums(y))
for (mode in c('full', 'doublet', 'multi')) {
  obj <- create.RCTD(puck, ref, max_cores = 1)
  set.seed(0)
  obj <- run.RCTD(obj, doublet_mode = mode)
  cat('K_val', mode, get('K_val', envir = globalenv()), '\n')
  cat('sigma', mode, obj@internal_vars$sigma, '\n')
  w <- matrix(0, ncol(obj@spatialRNA@counts), nlevels(ct),
              dimnames = list(colnames(obj@spatialRNA@counts), levels(ct)))
  if (mode == 'full') {
    w[,] <- as.matrix(obj@results$weights)[rownames(w), colnames(w)]
  } else if (mode == 'doublet') {
    df <- obj@results$results_df; wd <- obj@results$weights_doublet
    for (s in rownames(w)) {
      w[s, as.character(df[s, 'first_type'])] <- wd[s, 'first_type']
      w[s, as.character(df[s, 'second_type'])] <- wd[s, 'second_type']
    }
    write.csv(data.frame(spot_class = as.character(df$spot_class), first_type = as.character(df$first_type),
                         second_type = as.character(df$second_type), row.names = rownames(df)),
              file.path(p, 'r-doublet.csv'))
  } else {
    res <- obj@results
    for (i in seq_along(res)) w[i, res[[i]]$cell_type_list] <- unname(res[[i]]$sub_weights)
    write.csv(data.frame(cell_types = sapply(res, function(z) paste(z$cell_type_list, collapse = '|')),
                         row.names = rownames(w)), file.path(p, 'r-multi.csv'))
  }
  write.csv(w, file.path(p, paste0('r-weights-', mode, '.csv')))
}
'''


@unittest.skipUnless(r_oracle_switch.opt_in(), r_oracle_switch.reason())
class TestRCTDTruncationROracle(unittest.TestCase):
    def test_installed_spacexr_truncation(self):
        r, a = high_fixture()
        with tempfile.TemporaryDirectory() as directory:
            d = Path(directory)
            pd.DataFrame(r.X.toarray().T, index=r.var_names, columns=r.obs_names).to_csv(d/'reference.csv')
            pd.DataFrame(a.X.T.astype(int), index=a.var_names, columns=a.obs_names).to_csv(d/'spatial.csv')
            pd.DataFrame({'type': r.obs['type'].to_numpy()}).to_csv(d/'types.csv', index=False)
            (d/'oracle.R').write_text(ORACLE_R)
            done = subprocess.run([_paths.RSCRIPT, '--vanilla', str(d/'oracle.R'), str(d)],
                                  capture_output=True, text=True, check=True, env=_paths.r_env())
            info = [line.split() for line in done.stdout.splitlines() if line.startswith(('K_val', 'sigma'))]
            weights = {m: pd.read_csv(d/f'r-weights-{m}.csv', index_col=0) for m in ('full', 'doublet', 'multi')}
            doublet = pd.read_csv(d/'r-doublet.csv', index_col=0)
            multi = pd.read_csv(d/'r-multi.csv', index_col=0)
        self.assertEqual({tuple(x) for x in info if x[0] == 'K_val'},
                         {('K_val', m, '1000') for m in ('full', 'doublet', 'multi')})
        r_sigma = {x[1]: float(x[2]) for x in info if x[0] == 'sigma'}
        # Batch 20 (exact bounded QP + L1 stopping): was full .0007, restricted .0008 under SLSQP/L2;
        # R writes 15 significant digits, so 1e-9 leaves room only for that rounding.
        for mode, atol in (('full', 1e-9), ('doublet', 1e-9), ('multi', 1e-9)):
            z = quiet_run(*high_fixture(), mode=mode)
            self.assertEqual(z['fit']['truncated_entries'], 4)
            self.assertEqual(z['fit']['sigma'], r_sigma[mode])
            expected = weights[mode].loc[z['weights'].index, z['weights'].columns]
            np.testing.assert_allclose(z['weights'], expected, atol=atol, err_msg=mode)
            if mode == 'doublet':
                cols = ['spot_class', 'first_type', 'second_type']
                pd.testing.assert_frame_equal(z['diagnostics'][cols].astype(str),
                                              doublet.loc[z['weights'].index, cols].astype(str))
            if mode == 'multi':
                self.assertEqual(z['diagnostics']['cell_types'].map('|'.join).tolist(),
                                 multi.loc[z['weights'].index, 'cell_types'].tolist())


if __name__ == '__main__':
    unittest.main()
