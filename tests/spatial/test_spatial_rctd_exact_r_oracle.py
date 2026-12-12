"""Installed spacexr 2.2.1 oracle for the batch-20 RCTD port (synthetic counts only).

* Fixed sigma: per-spot full IRWLS (``solveIRWLS.weights``), ``process_bead_doublet``
  and the bulk fit (``decompose_full(bulk_mode = TRUE)``) against the vendored
  ``fit``/``restricted`` (exact bounded QP + L1 stopping): weights max_abs <= 1e-9,
  identical doublet classes/pairs, bulk weights rtol <= 1e-9.
* R RNG streams: ``sample(1:L, k)`` (``do_sample``, incl. ``k < L``) and the hashed
  ``sample2`` path against ``sctidy._r.random``.
* End to end (opt-in, ``SCTIDY_RUN_R_ORACLES=1``): ``set.seed(seed)`` before
  ``Reference()``/``SpatialRNA()``/``create.RCTD()``/``run.RCTD()`` versus
  ``run_rctd(random_seed=seed)``: identical sigma-fit spots (in order), identical
  ``chooseSigma`` entry subsets (sha256), identical sigma history and final sigma,
  platform-normalised profiles rtol <= 1e-9, full weights max_abs <= 1e-9; once
  with a reference type above 10000 cells (``Reference`` downsampling replay).
"""
from tests import _paths
import hashlib
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from tests import _oracle
from tests import r_oracle_switch
from sctidy._r.random import _RUnif, _sample_int_fast
from sctidy._vendor.rctd import fit
from sctidy._vendor.rctd.modes import restricted
from sctidy.spatial.deconvolution import run_rctd

PKG = {'spacexr': '2.2.1'}
TYPES = list('ABCD')

R_PRELUDE = r'''
suppressPackageStartupMessages({library(spacexr); library(Matrix)})
ns <- asNamespace('spacexr')
pk <- function(f) system.file('extdata', f, package = 'spacexr')
Q <- c(readRDS(pk('Qmat/Q_mat_1.rds')), readRDS(pk('Qmat/Q_mat_2.rds')), readRDS(pk('Qmat/Q_mat_3.rds')),
       readRDS(pk('Qmat/Q_mat_4.rds')), readRDS(pk('Qmat/Q_mat_5.rds')))
X_vals <- readRDS(pk('Qmat/X_vals.rds'))
'''

FIXED_R = R_PRELUDE + r'''
prof <- sctidy_in('profiles'); Y <- as.matrix(sctidy_in('counts')); numi <- sctidy_in('numi')
types <- colnames(prof); reg <- rownames(prof)
cti <- list(prof, types, length(types)); class_df <- data.frame(class = types, row.names = types)
for (sigma in sctidy_in('sigmas')) {
  ns$set_likelihood_vars(Q[[as.character(sigma)]], X_vals)
  Wf <- matrix(0, nrow(Y), length(types), dimnames = list(rownames(Y), types)); conv <- logical(nrow(Y))
  cls <- first <- second <- character(nrow(Y)); w1 <- w2 <- smin <- ssing <- numeric(nrow(Y))
  for (i in seq_len(nrow(Y))) {
    S <- data.matrix(prof[reg, types] * numi[i])
    r <- ns$solveIRWLS.weights(S, Y[i, ], numi[i], OLS = FALSE, constrain = FALSE, n.iter = 50, MIN_CHANGE = 0.001)
    Wf[i, ] <- r$weights; conv[i] <- r$converged
    d <- ns$process_bead_doublet(cti, reg, numi[i], Y[i, ], class_df = class_df, constrain = FALSE,
                                 MIN.CHANGE = 0.001, CONFIDENCE_THRESHOLD = 5, DOUBLET_THRESHOLD = 20)
    cls[i] <- as.character(d$spot_class); first[i] <- d$first_type; second[i] <- d$second_type
    w1[i] <- d$doublet_weights[1]; w2[i] <- d$doublet_weights[2]; smin[i] <- d$min_score; ssing[i] <- d$singlet_score
  }
  sctidy_out(paste0('full_', sigma), Wf); sctidy_out(paste0('conv_', sigma), conv)
  sctidy_out(paste0('doublet_', sigma), data.frame(spot_class = cls, first_type = first, second_type = second,
             first_weight = w1, second_weight = w2, min_score = smin, singlet_score = ssing, row.names = rownames(Y)))
}
bulk <- sctidy_in('bulk')
b <- ns$decompose_full(data.matrix(bulk[, types]), sctidy_in('bulk_numi'), bulk$count, verbose = FALSE,
                       constrain = FALSE, MIN_CHANGE = 1e-4, n.iter = 100, bulk_mode = TRUE)
sctidy_out('bulk_weights', unname(b$weights)); sctidy_out('bulk_converged', b$converged)
'''

STREAM_R = r'''
set.seed(11)
a <- sample(1:1200000, 1e6)          # do_sample with k < n (chooseSigma above 1e6 entries)
b <- sample(1:30000, 30000)          # full permutation on the continued stream
h <- sample(1:20000000, 5)           # n > 1e7, size <= n/2: hashed sample2
sctidy_out('a', a); sctidy_out('b', b); sctidy_out('h', h)
'''

E2E_R = R_PRELUDE + r'''
rc <- as.matrix(sctidy_in('reference')); sp <- as.matrix(sctidy_in('spatial'))
lab <- sctidy_in('labels'); ct <- factor(unname(lab)); names(ct) <- names(lab)
P <- new.env(); P$draws <- list(); P$sigmas <- integer()
trace('sample', where = baseenv(), print = FALSE, exit = quote({
  calls <- vapply(sys.calls(), function(z) paste(deparse(z[[1]]), collapse = ''), '')
  hit <- rev(calls[calls %in% c('choose_sigma_c', 'chooseSigma')])
  if (length(hit)) { P <- get('P', globalenv()); P$draws[[length(P$draws) + 1L]] <- list(hit[1], returnValue()) } }))
trace('chooseSigma', where = ns, print = FALSE, exit = quote({ P <- get('P', globalenv()); P$sigmas <- c(P$sigmas, returnValue()) }))
set.seed(sctidy_in('seed'))
ref <- Reference(as(rc, 'dgCMatrix'), ct, colSums(rc))
puck <- SpatialRNA(data.frame(x = seq_len(ncol(sp)), y = seq_len(ncol(sp)), row.names = colnames(sp)),
                   as(sp, 'dgCMatrix'), colSums(sp))
obj <- create.RCTD(puck, ref, max_cores = 1)
obj <- run.RCTD(obj, doublet_mode = 'full')
kind <- vapply(P$draws, `[[`, '', 1)
stopifnot(kind[1] == 'choose_sigma_c', all(kind[-1] == 'chooseSigma'), length(kind) == length(P$sigmas) + 1L)
sctidy_out('fit_ind', P$draws[[1]][[2]])
sctidy_out('entry_sha', vapply(P$draws[-1], function(d) paste(d[[2]], collapse = ','), ''))
sctidy_out('sigmas', as.integer(P$sigmas)); sctidy_out('sigma', obj@internal_vars$sigma)
sctidy_out('weights', as.matrix(obj@results$weights)); sctidy_out('renorm', as.matrix(obj@cell_type_info$renorm[[1]]))
sctidy_out('proportions', unname(obj@internal_vars$proportions)); sctidy_out('reg', obj@internal_vars$gene_list_reg)
sctidy_out('types', obj@cell_type_info$info[[2]]); sctidy_out('n_reference', ncol(ref@counts))
'''


def fixed_inputs():
    rng = np.random.default_rng(2020)
    p = np.ones((50, 4))
    for k in range(4):
        p[k*12:(k+1)*12, k] = 10
    p /= p.sum(axis=0)
    mix = np.array([[1, 0, 0, 0], [.6, .4, 0, 0], [.34, .33, .33, 0], [.25]*4, [0, 0, .1, .9], [.7, 0, .3, 0]])
    mix = np.r_[mix, rng.dirichlet(np.full(4, .5), size=24)]
    numi = rng.integers(300, 1500, size=len(mix)).astype(float)
    lam = numi[:, None] * (mix @ p.T) * np.exp(rng.normal(0, .4, (len(mix), 50)) - .08)
    y = rng.poisson(lam).astype(float)
    genes = [f'g{i}' for i in range(50)]
    spots = [f's{i}' for i in range(len(mix))]
    profiles = pd.DataFrame(p * np.linspace(.8, 1.2, 50)[:, None], index=genes, columns=TYPES)
    counts = pd.DataFrame(y, index=spots, columns=genes)
    bulk = profiles * y.sum(axis=0).sum()
    bulk['count'] = y.sum(axis=0) + 1
    return profiles, counts, pd.Series(numi, index=spots), bulk


def test_fixed_sigma_full_doublet_and_bulk(tmp_path):
    profiles, counts, numi, bulk = fixed_inputs()
    sigmas = [21, 60]
    out = _oracle.run_r(FIXED_R, inputs=dict(profiles=profiles, counts=counts, numi=numi, sigmas=np.array(sigmas),
                                             bulk=bulk, bulk_numi=float(counts.to_numpy().sum())),
                        packages=PKG, workdir=tmp_path).outputs
    s = profiles.to_numpy()
    y = counts.to_numpy()
    for sigma in sigmas:
        full = np.array([fit(s * n, y[i], n, sigma=sigma)[0] for i, n in enumerate(numi)])
        _oracle.compare(f'rctd full weights sigma {sigma}', full, out[f'full_{sigma}'].to_numpy(), atol=1e-9)
        assert [fit(s * n, y[i], n, sigma=sigma)[1] for i, n in enumerate(numi)] == list(out[f'conv_{sigma}'])
        r = out[f'doublet_{sigma}']
        weights, rows = [], []
        for i, n in enumerate(numi):
            w, d = restricted(s * n, y[i], n, sigma, 'doublet', confidence=5., penalty=20.)
            weights.append(w)
            rows.append((d['spot_class'], TYPES[d['first_index']], TYPES[d['second_index']], d['min_score'], d['singlet_score']))
        expected = np.zeros((len(numi), 4))
        for i, (_, row) in enumerate(r.iterrows()):
            expected[i, TYPES.index(row.first_type)] += row.first_weight
            expected[i, TYPES.index(row.second_type)] += row.second_weight
        assert [x[:3] for x in rows] == list(zip(r.spot_class, r.first_type, r.second_type))
        _oracle.compare(f'rctd doublet weights sigma {sigma}', np.array(weights), expected, atol=1e-9)
        _oracle.compare(f'rctd doublet min_score sigma {sigma}', [x[3] for x in rows], r.min_score.to_numpy(), rtol=1e-9)
        _oracle.compare(f'rctd doublet singlet_score sigma {sigma}', [x[4] for x in rows], r.singlet_score.to_numpy(), rtol=1e-9)
    bw, bc, _ = fit(bulk[TYPES].to_numpy(), bulk['count'].to_numpy(), float(y.sum()), bulk=True, iterations=100, tolerance=1e-4)
    assert bc == bool(out['bulk_converged'][0])
    _oracle.compare('rctd bulk weights', bw, out['bulk_weights'], rtol=1e-9)


def test_r_sample_streams(tmp_path):
    out = _oracle.run_r(STREAM_R, workdir=tmp_path).outputs
    u = _RUnif(11)
    np.testing.assert_array_equal(_sample_int_fast(u, 1200000, 1000000) + 1, out['a'])
    np.testing.assert_array_equal(_sample_int_fast(u, 30000, 30000) + 1, out['b'])
    np.testing.assert_array_equal(_sample_int_fast(u, 20000000, 5) + 1, out['h'])


def e2e_fixture(n_spots=1120, big_type=0, low_umi=0, seed=2030):
    """Three types x 40 genes; spots with log-normal noise (sigma well above the floor)."""
    rng = np.random.default_rng(seed)
    p = np.ones((40, 3))
    for k in range(3):
        p[k*12:(k+1)*12, k] = 9
    p /= p.sum(axis=0)
    sizes = [big_type or 30, 30, 30]
    cell_type = np.repeat(np.arange(3), sizes)
    rc = rng.poisson(1500 * p[:, cell_type].T).astype(float)
    if low_umi:
        rc[-low_umi:] = rng.multinomial(60, p[:, 2], size=low_umi)  # type C cells below Reference(min_UMI = 100)
    w = rng.dirichlet(np.full(3, .6), size=n_spots)
    q = (w @ p.T) * np.linspace(.8, 1.2, 40)
    q /= q.sum(axis=1)[:, None]
    umi = rng.integers(280, 900, size=n_spots)
    y = rng.poisson(umi[:, None] * q * np.exp(rng.normal(0, .6, q.shape) - .18)).astype(float)
    genes = pd.Index([f'g{i}' for i in range(40)])
    r = ad.AnnData(sparse.csr_matrix(rc), obs=pd.DataFrame({'type': np.array(list('ABC'))[cell_type]},
                                                           index=[f'c{i}' for i in range(len(rc))]),
                   var=pd.DataFrame(index=genes))
    a = ad.AnnData(sparse.csr_matrix(y), obs=pd.DataFrame({'lib': ['L'] * n_spots}, index=[f's{i}' for i in range(n_spots)]),
                   var=pd.DataFrame(index=genes))
    a.obsm['spatial'] = np.c_[np.arange(n_spots), np.arange(n_spots)].astype(float)
    return r, a


def compare_e2e(r, a, seed, workdir):
    out = _oracle.run_r(E2E_R, inputs=dict(
        reference=pd.DataFrame(r.X.toarray().T, index=r.var_names, columns=r.obs_names),
        spatial=pd.DataFrame(a.X.toarray().T, index=a.var_names, columns=a.obs_names),
        labels=r.obs['type'], seed=seed), packages=PKG, workdir=workdir, timeout=1800).outputs
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        z = run_rctd(r, a, cell_type_column='type', reference_source='X', spatial_source='X',
                     coordinate_key='spatial', library_column='lib', library='L', units='index',
                     mode='full', random_seed=seed)
    f = z['fit']
    assert list(out['types']) == list(z['weights'].columns)
    assert f['regression_genes'] == list(out['reg'])
    # (iii) identical sigma-fit spots in R's sampled order.
    assert f['sigma_spots'] == list(out['fit_ind'])
    # (iv) identical chooseSigma entry subsets, one per epoch.
    r_sha = [hashlib.sha256((np.array(v.split(','), dtype=np.int64) - 1).astype('<i8').tobytes()).hexdigest()
             for v in out['entry_sha']]
    assert f['sigma_entry_sha256'] == r_sha
    assert f['sigma_history'] == list(out['sigmas'])
    assert f['sigma'] == pytest.approx(float(out['sigma'][0]), abs=0)
    _oracle.compare('rctd e2e bulk weights', list(f['bulk_weights'].values()), out['proportions'], rtol=1e-9)
    renorm = out['renorm']
    _oracle.compare('rctd e2e renorm profiles', z['profiles'].loc[renorm.index, renorm.columns].to_numpy(),
                    renorm.to_numpy(), rtol=1e-9)
    rw = out['weights']
    _oracle.compare('rctd e2e full weights', z['weights'].loc[rw.index, rw.columns].to_numpy(), rw.to_numpy(), atol=1e-9)
    return z, out


@pytest.mark.skipif(not r_oracle_switch.opt_in(), reason=r_oracle_switch.reason())
def test_seed_replay_end_to_end(tmp_path):
    r, a = e2e_fixture()
    z, out = compare_e2e(r, a, 7, tmp_path)
    assert len(z['fit']['sigma_spots']) == 1000 < int((np.asarray(a.X.sum(axis=1)).ravel() > 300).sum())
    assert len(z['fit']['sigma_history']) >= 2 and not z['fit']['reference_downsampled']


@pytest.mark.skipif(not r_oracle_switch.opt_in(), reason=r_oracle_switch.reason())
def test_seed_replay_reference_downsampling(tmp_path):
    r, a = e2e_fixture(n_spots=60, big_type=10010, low_umi=3, seed=31)
    z, out = compare_e2e(r, a, 3, tmp_path)
    assert z['fit']['reference_downsampled']
    assert int(out['n_reference'][0]) == 10000 + 30 + 27
