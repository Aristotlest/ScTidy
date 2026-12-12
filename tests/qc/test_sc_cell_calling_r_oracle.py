"""R oracle for the multinomial emptyDrops subset (sctidy.qc.cell_calling).

Reference: DropletUtils 1.34.0 and edgeR 5.0.0 (Bioconductor 3.24, R 4.6.2; the port
follows the 1.26.0 / 4.4.2 sources, see docs/DROPLET_CELL_CALLING.md), run through ``Rscript --vanilla`` with ``_paths.r_env()``.
Only synthetic integer counts are used; R runs in the pytest tmp directory.

The port implements the multinomial null only, i.e. upstream ``alpha=Inf``. In
DropletUtils 1.26.0 and 1.34.0 the default is ``alpha=NULL`` (Dirichlet-multinomial with an
estimated alpha), so R is called with an explicit ``alpha=Inf``.

Bounds below were fixed before the comparison was first run.

Deterministic quantities (rtol 1e-12, or exact):
  * Simple Good-Turing proportions against ``edgeR::goodTuringProportions`` on
    three spectra: with unseen active genes (identical), fully observed with
    singletons (port = R / sum(R): the documented renormalization, because edgeR
    leaves the P0 = N1/N mass unallocated) and fully observed without
    singletons (P0 = 0, identical).
  * ambient profile against ``ambientProfileEmpty`` and ``metadata()$ambient``
    (inactive genes exactly zero), ``Total`` (exact), ``LogProb`` of tested
    droplets (for ``test.ambient=FALSE`` and ``TRUE``), the NA pattern of
    ``PValue``/``Limited``/``FDR`` (ambient exclusion from BH), retention
    ``Total >= retain`` (exact), and BH with retained rows set to zero applied to
    R's own PValue reproducing R's FDR.

Monte Carlo quantities (niters = n = 10000, independent RNG streams):
  * p-values. Both implementations report (hits + 1)/(n + 1) with
    hits ~ Binomial(n, p) for the same conditional-multinomial tail p, so
    Var(p_py - p_R) ~= 2 p (1 - p) / n. With pbar the mean of the two estimates
    the bound per droplet is
        |p_py - p_R| <= 5 * sqrt(2 * pbar * (1 - pbar) / n) + 2 / (n + 1).
    Five standard errors give a two-sided normal tail of ~6e-7 per droplet, i.e.
    < 1e-4 over the ~100 tested droplets; the 2/(n + 1) term absorbs the +1
    offset and lattice effects near the p-value floor, and the port's
    conservative near-tie counting (R counts exact ``<=`` only).
  * Limited: identical NA pattern; TRUE in both for every strong cell.
  * calls at FDR = 0.001: identical on the strong-cell and null groups (all
    strong cells selected by both). The weak group is designed to lie near the
    threshold and is excluded from the call comparison (still in the p bound).
    A null droplet is selected only if its p falls below ~0.001 * 41 / 100;
    over 50 null droplets and two implementations the chance of a spurious
    disagreement is roughly 4% for the fixed seeds, accepted and predeclared.
"""
import os
import subprocess

from tests import _paths
import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import io as spio
from scipy import sparse

from sctidy._r.stats import p_adjust_bh
from sctidy.qc.cell_calling import _good_turing, call_droplet_cells, select_droplet_cells

RSCRIPT = _paths.RSCRIPT
pytestmark = pytest.mark.skipif(not os.path.exists(RSCRIPT), reason='reference Rscript missing')

LOWER, RETAIN, NITERS, SEED, FDR = 100, 2000, 10000, 20261126, 0.001
N_AMBIENT, N_NULL, N_STRONG, N_WEAK = 600, 50, 40, 10
RTOL = 1e-12

R_SCRIPT = r'''
suppressPackageStartupMessages({library(Matrix); library(DropletUtils); library(edgeR)})
args <- commandArgs(TRUE)
lower <- as.integer(args[1]); retain <- as.numeric(args[2]); niters <- as.integer(args[3])
seed <- as.integer(args[4])
m <- as(as(readMM("counts.mtx"), "CsparseMatrix"), "dgCMatrix")
num <- function(x) ifelse(is.na(x), "NA", sprintf("%.17g", x))
lgl <- function(x) ifelse(is.na(x), "NA", ifelse(x, "TRUE", "FALSE"))
writeLines(c(as.character(packageVersion("DropletUtils")), as.character(packageVersion("edgeR"))),
           "versions.txt")
set.seed(seed)
e <- emptyDrops(m, lower=lower, retain=retain, alpha=Inf, niters=niters, test.ambient=FALSE)
write.table(data.frame(Total=e$Total, LogProb=num(e$LogProb), PValue=num(e$PValue),
                       Limited=lgl(e$Limited), FDR=num(e$FDR)),
            "emptydrops.tsv", sep="\t", quote=FALSE, row.names=FALSE)
writeLines(num(metadata(e)$ambient), "ambient_metadata.txt")
writeLines(num(metadata(e)$retain), "retain.txt")
writeLines(num(ambientProfileEmpty(m, lower=lower)), "ambient_profile.txt")
set.seed(seed)
t <- testEmptyDrops(m, lower=lower, alpha=Inf, niters=1000L, test.ambient=TRUE)
writeLines(num(t$LogProb), "logprob_test_ambient.txt")
set.seed(seed)
ea <- emptyDrops(m, lower=lower, retain=retain, alpha=Inf, niters=1000L, test.ambient=TRUE)
writeLines(num(ea$FDR), "fdr_test_ambient.txt")
for (name in c("gt_unseen", "gt_full_singletons", "gt_full_no_singletons")) {
    x <- as.integer(readLines(paste0(name, ".txt")))
    writeLines(num(goodTuringProportions(matrix(x))[, 1]), paste0(name, ".out"))
}
'''


def _synthetic():
    rng = np.random.default_rng(SEED)
    n_amb_genes, n_cell_only, n_inactive = 180, 12, 8
    n_genes = n_amb_genes + n_cell_only + n_inactive
    ambient = np.zeros(n_genes)
    ambient[:n_amb_genes] = rng.lognormal(0.0, 2.0, n_amb_genes)
    ambient /= ambient.sum()
    cell = np.zeros(n_genes)
    cell[:n_amb_genes + n_cell_only] = rng.permutation(rng.lognormal(0.0, 1.0, n_amb_genes + n_cell_only))
    cell /= cell.sum()
    strong = 0.2 * ambient + 0.8 * cell
    weak = 0.85 * ambient + 0.15 * cell
    groups, rows = [], []
    for group, n, low, high, profile in [('ambient', N_AMBIENT, 0, LOWER, ambient),
                                         ('null', N_NULL, LOWER + 1, 400, ambient),
                                         ('strong', N_STRONG, 500, 3000, strong),
                                         ('weak', N_WEAK, 150, 400, weak)]:
        for total in rng.integers(low, high + 1, n):
            rows.append(rng.multinomial(int(total), profile))
            groups.append(group)
    x = np.vstack(rows)
    order = rng.permutation(len(x))
    x, groups = x[order], np.asarray(groups)[order]
    return x, groups


def _read(path):
    return np.array([np.nan if v == 'NA' else float(v) for v in path.read_text().split()])


@pytest.fixture(scope='module')
def oracle(tmp_path_factory):
    x, groups = _synthetic()
    totals = x.sum(axis=1)
    active = x.sum(axis=0) > 0
    pooled = x[totals <= LOWER].sum(axis=0)
    # Preconditions on the synthetic design (not on any compared outcome).
    assert (totals == 0).any() and (totals >= RETAIN).any()
    assert (~active).any() and ((pooled == 0) & active).any() and (pooled == 1).any()
    spectra = {'gt_unseen': pooled[active]}
    rng = np.random.default_rng(SEED + 1)
    spectra['gt_full_singletons'] = np.r_[1, 1, 1, 1 + rng.negative_binomial(2, 0.15, 150)]
    spectra['gt_full_no_singletons'] = np.r_[2, 2, 3, 2 + rng.negative_binomial(2, 0.1, 150)]
    assert (spectra['gt_full_singletons'] > 0).all()
    assert (spectra['gt_full_no_singletons'] >= 2).all()

    work = tmp_path_factory.mktemp('emptydrops_oracle')
    spio.mmwrite(str(work / 'counts.mtx'), sparse.coo_matrix(x.T.astype(np.int64)), field='integer')
    for name, values in spectra.items():
        (work / f'{name}.txt').write_text('\n'.join(map(str, values.astype(int))) + '\n')
    (work / 'oracle.R').write_text(R_SCRIPT)
    env = _paths.r_env()
    env.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    proc = subprocess.run([RSCRIPT, '--vanilla', 'oracle.R', str(LOWER), str(RETAIN), str(NITERS),
                           str(SEED)], cwd=work, env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-3000:]

    a = ad.AnnData(sparse.csr_matrix(x.astype(np.float64)),
                   obs=pd.DataFrame({'capture': 'L1', 'group': groups},
                                    index=[f'd{i}' for i in range(len(x))]),
                   var=pd.DataFrame(index=[f'g{j}' for j in range(x.shape[1])]))
    kwargs = dict(raw_droplets=True, source='X', library_column='capture', lower=LOWER,
                  retain=RETAIN, random_seed=SEED)
    py = call_droplet_cells(a, n_iter=NITERS, **kwargs)
    py_ambient = call_droplet_cells(a, n_iter=1000, test_ambient=True, **kwargs)
    r = pd.read_csv(work / 'emptydrops.tsv', sep='\t', na_values=['NA'])
    # scTidy renames LogProb/PValue/FDR on its public tables; the R oracle keeps
    # R's own column names and this comparison maps back explicitly.
    py_public = py
    py = dict(py, statistics=py['statistics'].rename(
        columns={'log_prob': 'LogProb', 'p_value': 'PValue', 'fdr': 'FDR'}))
    py_ambient = dict(py_ambient, statistics=py_ambient['statistics'].rename(
        columns={'log_prob': 'LogProb', 'p_value': 'PValue', 'fdr': 'FDR'}))
    return dict(x=x, groups=groups, active=active, spectra=spectra, work=work, py=py, py_public=py_public,
                py_ambient=py_ambient, r=r,
                versions=(work / 'versions.txt').read_text().split())


def test_reference_versions(oracle):
    assert oracle['versions'] == ['1.34.0', '5.0.0']


def test_good_turing_proportions(oracle):
    work, spectra = oracle['work'], oracle['spectra']
    r_unseen = _read(work / 'gt_unseen.out')
    np.testing.assert_allclose(_good_turing(spectra['gt_unseen']), r_unseen, rtol=RTOL, atol=0)
    assert abs(r_unseen.sum() - 1) < 1e-12
    r_full = _read(work / 'gt_full_singletons.out')
    assert r_full.sum() < 1 - 1e-3          # edgeR leaves P0 = N1/N unallocated
    np.testing.assert_allclose(_good_turing(spectra['gt_full_singletons']), r_full / r_full.sum(),
                               rtol=RTOL, atol=0)
    r_none = _read(work / 'gt_full_no_singletons.out')
    np.testing.assert_allclose(_good_turing(spectra['gt_full_no_singletons']), r_none, rtol=RTOL, atol=0)


def test_ambient_profile(oracle):
    prob = oracle['py']['ambient']['probability'].to_numpy()
    r_profile = _read(oracle['work'] / 'ambient_profile.txt')
    np.testing.assert_allclose(prob, r_profile, rtol=RTOL, atol=0)
    assert (prob[~oracle['active']] == 0).all() and (r_profile[~oracle['active']] == 0).all()
    np.testing.assert_allclose(prob[oracle['active']], _read(oracle['work'] / 'ambient_metadata.txt'),
                               rtol=RTOL, atol=0)


def test_deterministic_statistics(oracle):
    s, r = oracle['py']['statistics'], oracle['r']
    np.testing.assert_array_equal(s['Total'].to_numpy(), r['Total'].to_numpy())
    tested = r['PValue'].notna().to_numpy()
    np.testing.assert_array_equal(s['Tested'].to_numpy(), tested)
    np.testing.assert_array_equal(tested, (r['Total'] > LOWER).to_numpy())
    np.testing.assert_array_equal(s['PValue'].notna().to_numpy(), tested)
    np.testing.assert_array_equal(s['LogProb'].notna().to_numpy(), r['LogProb'].notna().to_numpy())
    np.testing.assert_array_equal(s['Limited'].notna().to_numpy(), r['Limited'].notna().to_numpy())
    np.testing.assert_array_equal(s['FDR'].notna().to_numpy(), r['FDR'].notna().to_numpy())
    np.testing.assert_allclose(s['LogProb'].to_numpy()[tested], r['LogProb'].to_numpy()[tested],
                               rtol=RTOL, atol=0)
    assert float(oracle['work'].joinpath('retain.txt').read_text()) == RETAIN
    retained = (r['Total'] >= RETAIN).to_numpy()
    assert retained.any()
    np.testing.assert_array_equal(s['Retained'].to_numpy(), retained)
    # BH with retained rows at zero, applied to R's own p-values, reproduces R's FDR.
    p = np.where(retained, 0.0, r['PValue'].to_numpy())[tested]
    np.testing.assert_allclose(p_adjust_bh(p), r['FDR'].to_numpy()[tested], rtol=RTOL, atol=0)


def test_test_ambient_logprob_and_exclusion(oracle):
    s, r = oracle['py_ambient']['statistics'], oracle['r']
    r_logp = _read(oracle['work'] / 'logprob_test_ambient.txt')
    tested = (r['Total'] > 0).to_numpy()
    np.testing.assert_array_equal(~np.isnan(r_logp), tested)
    np.testing.assert_array_equal(s['Tested'].to_numpy(), tested)
    np.testing.assert_allclose(s['LogProb'].to_numpy()[tested], r_logp[tested], rtol=RTOL, atol=0)
    r_fdr = _read(oracle['work'] / 'fdr_test_ambient.txt')
    np.testing.assert_array_equal(~np.isnan(r_fdr), (r['Total'] > LOWER).to_numpy())
    np.testing.assert_array_equal(s['FDR'].notna().to_numpy(), ~np.isnan(r_fdr))


def test_monte_carlo_pvalues_within_predeclared_bound(oracle):
    s, r = oracle['py']['statistics'], oracle['r']
    tested = r['PValue'].notna().to_numpy()
    p_py, p_r = s['PValue'].to_numpy()[tested], r['PValue'].to_numpy()[tested]
    pbar = (p_py + p_r) / 2
    bound = 5 * np.sqrt(2 * pbar * (1 - pbar) / NITERS) + 2 / (NITERS + 1)
    ratio = np.abs(p_py - p_r) / bound
    print(f'max |p_py - p_R| = {np.abs(p_py - p_r).max():.3g}; max ratio to bound = {ratio.max():.3f}; '
          f'n tested = {tested.sum()}')
    assert (ratio <= 1).all(), np.flatnonzero(ratio > 1)


def test_limited_and_calls(oracle):
    s, r, groups = oracle['py']['statistics'], oracle['r'], oracle['groups']
    strong = groups == 'strong'
    assert s['Limited'].to_numpy()[strong].astype(bool).all()
    assert r['Limited'].to_numpy()[strong].astype(bool).all()
    py_call = select_droplet_cells(oracle['py_public'], fdr_cutoff=FDR).to_numpy()
    r_call = r['FDR'].le(FDR).fillna(False).to_numpy()
    assert py_call[strong].all() and r_call[strong].all()
    compared = strong | (groups == 'null')
    np.testing.assert_array_equal(py_call[compared], r_call[compared])
    weak = groups == 'weak'
    print(f'weak group selected: python {py_call[weak].sum()}/{weak.sum()}, R {r_call[weak].sum()}/{weak.sum()}')
