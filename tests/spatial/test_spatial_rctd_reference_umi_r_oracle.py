"""Installed spacexr 2.2.1 oracle for the RCTD reference population (batch 22; synthetic counts only).

spacexr ``Reference(min_UMI = 100)`` keeps only reference cells with UMI >= 100
(all-gene totals); ``create.RCTD`` -> ``process_cell_type_info(CELL_MIN = 25)``
counts cells per type on that filtered (and possibly downsampled) reference and
``get_cell_type_info`` averages counts/UMI over it.

Fixture: a reference with cells below 100 UMI (incl. zero-UMI cells, a cell at
exactly 100 kept, a type left with exactly 25 cells) and no type above 10000.

* Default (pinned Rscript present): ``Reference()`` + ``create.RCTD()``: same
  Reference size and per-type counts, raw ``get_cell_type_info`` profiles
  rtol <= 1e-12 (the pre-batch-22 all-cell average differs by > 1e-2).
* Error conditions (default): a type pushed below 25 cells by the filter (24 and
  0 cells) and no cell with UMI >= 100 stop R and raise ``ValueError`` in scTidy.
* Opt-in (``SCTIDY_RUN_R_ORACLES=1``, ~2 min): end to end with the same
  ``set.seed``, full and doublet: identical sigma-fit spots, sigma history and
  final sigma, profiles rtol <= 1e-12, weights atol <= 1e-9, identical doublet
  classes and pairs; and a type above 10000 cells plus a type whose cells are all
  below 100 UMI: R's downsampling ``droplevels`` drops that type; scTidy drops it
  with a RuntimeWarning and matches R's types, profiles and weights.
"""
from tests import _paths
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from tests import _oracle
from tests import r_oracle_switch
from sctidy.spatial.deconvolution import run_rctd

PKG = {'spacexr': '2.2.1'}

R_PRELUDE = r'''
suppressPackageStartupMessages({library(spacexr); library(Matrix)})
rc <- as.matrix(sctidy_in('reference')); sp <- as.matrix(sctidy_in('spatial'))
lab <- sctidy_in('labels'); ct <- factor(unname(lab)); names(ct) <- names(lab)
puck <- SpatialRNA(data.frame(x = seq_len(ncol(sp)), y = seq_len(ncol(sp)), row.names = colnames(sp)),
                   as(sp, 'dgCMatrix'), colSums(sp))
'''

# run_rctd.R pattern: Reference(counts, factor(labels), nUMI = colSums(counts)).
E2E_R = R_PRELUDE + r'''
ns <- asNamespace('spacexr')
P <- new.env(); P$draws <- list(); P$sigmas <- integer()
trace('sample', where = baseenv(), print = FALSE, exit = quote({
  calls <- vapply(sys.calls(), function(z) paste(deparse(z[[1]]), collapse = ''), '')
  if ('choose_sigma_c' %in% calls && !('chooseSigma' %in% calls)) {
    P <- get('P', globalenv()); P$draws[[length(P$draws) + 1L]] <- returnValue() } }))
trace('chooseSigma', where = ns, print = FALSE, exit = quote({ P <- get('P', globalenv()); P$sigmas <- c(P$sigmas, returnValue()) }))
for (mode in sctidy_in('modes')) {
  P$draws <- list(); P$sigmas <- integer()
  set.seed(sctidy_in('seed'))
  ref <- Reference(as(rc, 'dgCMatrix'), ct, colSums(rc))
  obj <- create.RCTD(puck, ref, max_cores = 1)
  obj <- run.RCTD(obj, doublet_mode = mode)
  types <- obj@cell_type_info$info[[2]]
  w <- matrix(0, ncol(obj@spatialRNA@counts), length(types), dimnames = list(colnames(obj@spatialRNA@counts), types))
  if (mode == 'full') {
    w[,] <- as.matrix(obj@results$weights)[rownames(w), types]
  } else {
    df <- obj@results$results_df; wd <- obj@results$weights_doublet
    for (s in rownames(w)) {
      w[s, as.character(df[s, 'first_type'])] <- wd[s, 'first_type']
      w[s, as.character(df[s, 'second_type'])] <- wd[s, 'second_type']
    }
    sctidy_out('doublet', data.frame(spot_class = as.character(df$spot_class), first_type = as.character(df$first_type),
                                     second_type = as.character(df$second_type), row.names = rownames(df)))
  }
  sctidy_out(paste0('weights_', mode), w)
  sctidy_out(paste0('sigma_', mode), obj@internal_vars$sigma)
  sctidy_out(paste0('sigmas_', mode), as.integer(P$sigmas))
  sctidy_out(paste0('fit_ind_', mode), P$draws[[1]])
}
sctidy_out('types', types)
sctidy_out('profiles', as.matrix(obj@cell_type_info$info[[1]]))
sctidy_out('n_reference', ncol(ref@counts))
tab <- table(ref@cell_types); sctidy_out('table', setNames(as.integer(tab), names(tab)))
'''

PROFILE_R = R_PRELUDE + r'''
ref <- Reference(as(rc, 'dgCMatrix'), ct, colSums(rc))
obj <- create.RCTD(puck, ref, max_cores = 1)
sctidy_out('types', obj@cell_type_info$info[[2]])
sctidy_out('profiles', as.matrix(obj@cell_type_info$info[[1]]))
sctidy_out('n_reference', ncol(ref@counts))
tab <- table(ref@cell_types); sctidy_out('table', setNames(as.integer(tab), names(tab)))
'''

ERROR_R = R_PRELUDE + r'''
msg <- tryCatch({
  ref <- suppressWarnings(Reference(as(rc, 'dgCMatrix'), ct, colSums(rc)))
  obj <- create.RCTD(puck, ref, max_cores = 1)
  'no error'
}, error = function(e) conditionMessage(e))
sctidy_out('message', msg)
'''


def fixture(n_spots=150, low=None, big_type=0, seed=2222):
    """Three types x 40 genes. ``low`` maps a type to the UMI totals of extra cells drawn
    from another type's profile (so including them would move the profiles)."""
    low = {'A': [60, 0, 99, 100], 'B': [80, 0], 'C': [50, 70, 99, 20, 90, 0]} if low is None else low
    rng = np.random.default_rng(seed)
    p = np.ones((40, 3))
    for k in range(3):
        p[k*12:(k+1)*12, k] = 9
    p /= p.sum(axis=0)
    sizes = {'A': big_type or 30, 'B': 30, 'C': 25}
    rows, labels = [], []
    for k, t in enumerate('ABC'):
        rows.append(rng.poisson(1500 * p[:, [k] * sizes[t]].T))
        labels += [t] * sizes[t]
        for u in low.get(t, []):
            rows.append(rng.multinomial(u, p[:, (k + 1) % 3])[None, :])
            labels.append(t)
    rc = np.vstack(rows).astype(float)
    order = rng.permutation(len(rc))         # interleave filtered cells with kept ones
    rc, labels = rc[order], np.asarray(labels)[order]
    w = rng.dirichlet(np.full(3, .6), size=n_spots)
    q = (w @ p.T) * np.linspace(.8, 1.2, 40)
    q /= q.sum(axis=1)[:, None]
    umi = rng.integers(280, 900, size=n_spots)
    y = rng.poisson(umi[:, None] * q * np.exp(rng.normal(0, .6, q.shape) - .18)).astype(float)
    genes = pd.Index([f'g{i}' for i in range(40)])
    r = ad.AnnData(sparse.csr_matrix(rc), obs=pd.DataFrame({'type': labels}, index=[f'c{i}' for i in range(len(rc))]),
                   var=pd.DataFrame(index=genes))
    a = ad.AnnData(sparse.csr_matrix(y), obs=pd.DataFrame({'lib': ['L'] * n_spots}, index=[f's{i}' for i in range(n_spots)]),
                   var=pd.DataFrame(index=genes))
    a.obsm['spatial'] = np.c_[np.arange(n_spots), np.arange(n_spots)].astype(float)
    return r, a


def r_inputs(r, a, **extra):
    return dict(reference=pd.DataFrame(r.X.toarray().T, index=r.var_names, columns=r.obs_names),
                spatial=pd.DataFrame(a.X.toarray().T, index=a.var_names, columns=a.obs_names),
                labels=r.obs['type'], **extra)


def run(r, a, **kw):
    return run_rctd(r, a, cell_type_column='type', reference_source='X', spatial_source='X',
                    coordinate_key='spatial', library_column='lib', library='L', units='index', **kw)


def compare_reference(z, out, label):
    f = z['fit']
    assert list(z['weights'].columns) == list(out['types'])
    assert f['reference_cells'] == int(out['n_reference'][0])
    assert f['reference_cells_per_type'] == {k: int(v) for k, v in out['table'].items()}
    # Raw get_cell_type_info profiles on the bulk-marker genes: corrected / platform factor.
    raw = z['profiles'].div(z['platform'], axis=0)
    rp = out['profiles'].loc[raw.index, raw.columns]
    _oracle.compare(f'rctd reference-umi raw profiles ({label})', raw.to_numpy(), rp.to_numpy(), rtol=1e-12)


def compare(r, a, out, mode, seed):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        z = run(r, a, mode=mode, random_seed=seed)
    f = z['fit']
    compare_reference(z, out, mode)
    assert f['sigma_spots'] == list(out[f'fit_ind_{mode}'])
    assert f['sigma_history'] == list(out[f'sigmas_{mode}'])
    assert f['sigma'] == pytest.approx(float(out[f'sigma_{mode}'][0]), abs=0)
    rw = out[f'weights_{mode}']
    _oracle.compare(f'rctd reference-umi {mode} weights', z['weights'].loc[rw.index, rw.columns].to_numpy(),
                    rw.to_numpy(), atol=1e-9)
    if mode == 'doublet':
        cols = ['spot_class', 'first_type', 'second_type']
        d = out['doublet']
        pd.testing.assert_frame_equal(z['diagnostics'].loc[d.index, cols].astype(str), d[cols].astype(str))
    return z


def test_reference_umi_filter_profiles(tmp_path):
    r, a = fixture(n_spots=60)
    n = np.asarray(r.X.sum(axis=1)).ravel()
    assert (n == 0).sum() == 3 and (n == 100).sum() == 1 and ((n > 0) & (n < 100)).sum() == 8
    out = _oracle.run_r(PROFILE_R, inputs=r_inputs(r, a), packages=PKG, workdir=tmp_path).outputs
    # R Reference keeps 31 A (incl. the 100-UMI cell), 30 B and exactly 25 C cells.
    assert dict(out['table']) == {'A': 31, 'B': 30, 'C': 25}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        z = run(r, a)
    compare_reference(z, out, 'full')
    f = z['fit']
    assert (f['reference_cells'], f['reference_cells_below_min_umi'], f['reference_dropped_types']) == (86, 11, [])
    assert not f['reference_downsampled']
    # Sensitivity: averaging all cells (the pre-batch-22 population) moves the profiles well beyond rtol.
    x, codes = r.X.toarray(), r.obs['type'].to_numpy()
    keep = n > 0
    every = np.column_stack([(x[keep & (codes == t)] / n[keep & (codes == t), None]).mean(axis=0) for t in 'ABC'])
    rp = out['profiles'].loc[r.var_names, list('ABC')].to_numpy()
    assert np.max(np.abs(every - rp) / rp) > 1e-2


@pytest.mark.skipif(not r_oracle_switch.opt_in(), reason=r_oracle_switch.reason())
def test_reference_umi_filter_end_to_end(tmp_path):
    r, a = fixture()
    out = _oracle.run_r(E2E_R, inputs=r_inputs(r, a, seed=5, modes=['full', 'doublet']), packages=PKG,
                        workdir=tmp_path, timeout=1800).outputs
    assert dict(out['table']) == {'A': 31, 'B': 30, 'C': 25}
    for mode in ('full', 'doublet'):
        z = compare(r, a, out, mode, 5)
    assert z['fit']['reference_cells_below_min_umi'] == 11


@pytest.mark.parametrize('low, below', [
    ({'C': []}, 'C (24)'),                    # 25 C cells with one moved below 100 UMI -> 24
    ({'C': [50] * 30, 'A': [], 'B': []}, 'C (0)'),
])
def test_type_below_25_after_filter(tmp_path, low, below):
    r, a = fixture(n_spots=40, low=low)
    if below == 'C (24)':
        c = np.flatnonzero(r.obs['type'].eq('C'))[0]
        x = r.X.toarray(); x[c] = 0; x[c, 0] = 99
        r = ad.AnnData(sparse.csr_matrix(x), obs=r.obs.copy(), var=r.var.copy())
    else:   # every C cell below 100 UMI (the 25 regular ones too)
        x = r.X.toarray(); c = np.flatnonzero(r.obs['type'].eq('C'))
        x[c] = np.minimum(x[c], 1)
        assert (x[c].sum(axis=1) < 100).all()
        r = ad.AnnData(sparse.csr_matrix(x), obs=r.obs.copy(), var=r.var.copy())
    out = _oracle.run_r(ERROR_R, inputs=r_inputs(r, a), packages=PKG, workdir=tmp_path).outputs
    assert 'need a minimum of 25 cells for each cell type' in str(out['message'][0])
    with pytest.raises(ValueError, match=r'>=25 cells with UMI >= 100 per cell type.*below: ' + below.replace('(', r'\(').replace(')', r'\)')):
        run(r, a)


def test_no_reference_cell_with_100_umi(tmp_path):
    r, a = fixture(n_spots=40, low={})
    r = ad.AnnData(sparse.csr_matrix(np.minimum(r.X.toarray(), 1)), obs=r.obs.copy(), var=r.var.copy())
    assert np.asarray(r.X.sum(axis=1)).max() < 100
    out = _oracle.run_r(ERROR_R, inputs=r_inputs(r, a), packages=PKG, workdir=tmp_path).outputs
    assert 'less than min_UMI' in str(out['message'][0])
    with pytest.raises(ValueError, match='no reference cell has UMI >= 100'):
        run(r, a)


@pytest.mark.skipif(not r_oracle_switch.opt_in(), reason=r_oracle_switch.reason())
def test_downsampling_drops_type_without_qualifying_cells(tmp_path):
    r, a = fixture(n_spots=60, big_type=10010, low={'B': [60, 0]}, seed=41)
    x, c = r.X.toarray(), np.flatnonzero(r.obs['type'].eq('C'))
    x[c] = np.minimum(x[c], 1)
    r = ad.AnnData(sparse.csr_matrix(x), obs=r.obs.copy(), var=r.var.copy())
    out = _oracle.run_r(E2E_R, inputs=r_inputs(r, a, seed=9, modes=['full']), packages=PKG,
                        workdir=tmp_path, timeout=1800).outputs
    assert list(out['types']) == ['A', 'B'] and dict(out['table']) == {'A': 10000, 'B': 30}
    with pytest.warns(RuntimeWarning, match='dropped.*C'):
        run(r, a, random_seed=9)
    z = compare(r, a, out, 'full', 9)
    f = z['fit']
    assert f['reference_downsampled'] and f['reference_dropped_types'] == ['C']
    assert (f['reference_cells'], f['reference_cells_below_min_umi']) == (10030, 27)
