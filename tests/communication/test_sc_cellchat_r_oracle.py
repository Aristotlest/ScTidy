"""Live R oracle for the native CellChat communication core (sctidy.communication.cellchat).

Reference: CellChat 2.2.0.9001 at GitHub commit
75253cd0c9e68410e6e721a6d3a0419a1d7e358f (installed from that tarball, so its
DESCRIPTION carries no RemoteSha; the commit is the R 4.6.2 / Bioconductor 3.24
environment lock), the single version installed there, run through
``Rscript --vanilla`` with ``_paths.r_env()``. The port itself was adapted from
623f48f (CellChat 2.2.0, ``cc._CELLCHAT_COMMIT``); between the two commits the
core differs only in ``triMean`` (``collapse::fquantile`` vs ``stats::quantile``
type 7, <= 5e-14 relative), the spatial-only ``computeCellDistance`` and the
execution-only permutation loop.
Only synthetic expression and a tiny synthetic ligand-receptor database are used
(no CellChatDB table is read); R runs in the pytest tmp directory. Numbers cross
the Python/R boundary as raw little-endian float64/int32, so inputs are identical
bit for bit.

Design: 258 cells in four groups (110/80/60/8, shuffled); 16 resource genes plus
one background gene that holds the global maximum (R ``data.signaling`` is set to
the full matrix, so both sides scale by the same maximum); six interactions that
cover a plain pair, a pair with a zero score everywhere, two-subunit ligand and
receptor complexes, single- and multi-gene agonists, an antagonist and
activating/inhibitory co-receptors. Run A uses ``type="triMean"``, nboot = 1000,
then ``filterCommunication(min.cells = 10)`` (the 8-cell group is excluded),
``computeCommunProbPathway`` and ``aggregateNet`` at thresh 0.05. Run B uses
``type="truncatedMean", trim = 0`` (``mean(x, trim = 0)`` is the plain mean,
i.e. ``aggregator="mean"``), ``population.size = TRUE``, nboot = 200, no filter.

Bounds below were fixed before the comparison was first run.

Deterministic quantities, rtol 1e-12, atol 0 (the port evaluates the same
closed-form expressions; only summation/multiplication order and R's long-double
``mean`` differ, a few ulp at most):
  * ``triMean`` on edge-case vectors (n = 1..101, ties, all zeros, mostly zeros):
    623f48f ``mean(stats::quantile(x, c(.25, .5, .5, .75)))`` and 75253cd
    ``collapse::fquantile`` both use quantile type 7, NumPy's default
    ``linear`` method (they differ in evaluation order only);
  * per-group averages of the max-scaled matrix (triMean and mean);
  * communication probabilities ``prob`` of runs A and B (true zeros exact);
  * after the filter: pathway sums (``netP$prob`` for R's significant pathways;
    every other pathway is zero in the port) and ``aggregateNet`` weights;
    network counts exact.

Permutation p-values: the port draws permutations with NumPy, not R's RNG.
  * Exact parity given identical permutations: R's permutation matrix
    (``set.seed(seed.use); replicate(nboot, sample.int(nC, nC))``, exactly what
    ``computeCommunProb`` draws) is injected in place of NumPy's generator. Both
    sides then count ``boot > observed`` strictly over the same permutations, so
    p-values must be identical, as must ``significant`` calls, the set of
    significant interactions (R ``net$LRs``) and pathways. Precondition (not an
    outcome): every nonzero observed score differs from every permutation score
    by a relative gap > 1e-9, so ulp-level arithmetic differences cannot flip a
    comparison.
  * NumPy RNG (the production path), nboot = 1000 on both sides with independent
    streams: each p is a Binomial(B, p*)/B estimate of the same permutation tail
    probability p*, so Var(p_py - p_R) ~= 2 p* (1 - p*) / B. With pbar the mean
    of both estimates, per entry
        |p_py - p_R| <= 5 * sqrt(2 * pbar * (1 - pbar) / B) + 2 / B.
    Five standard errors give a two-sided normal tail ~6e-7 per entry (< 1e-4
    over the 96 entries); 2 / B absorbs lattice effects near p = 0. Significant
    calls (prob > 0, p < 0.05) must agree for every entry whose R p-value lies
    outside 0.05 +/- (5 * sqrt(2 * 0.05 * 0.95 / B) + 2 / B).
"""
import os
import subprocess
from unittest import mock

from tests import _paths
import anndata as ad
import numpy as np
import pandas as pd
import pytest

from sctidy.communication import cellchat as cc

RSCRIPT = _paths.RSCRIPT
pytestmark = pytest.mark.skipif(not os.path.exists(RSCRIPT), reason='reference Rscript missing')

SEED, SEED_A, SEED_B, SEED_PY = 20261126, 7, 11, 20261127
NBOOT_A, NBOOT_B = 1000, 200
KH, HILL_N, THRESH, MIN_CELLS = 0.5, 1, 0.05, 10
RTOL = 1e-12
GROUP_SIZES = {'Alpha': 110, 'Beta': 80, 'Gamma': 60, 'Delta': 8}
GENES = ['L1', 'L2', 'L3', 'L4a', 'L4b', 'R1', 'R2', 'R3a', 'R3b', 'R5',
         'CA1', 'CA2', 'CI1', 'AG1', 'AG2', 'AN1', 'BG1']
# Poisson means per group (Alpha, Beta, Gamma, Delta).
MU = {'L1': (6, .8, .8, 1), 'L2': (1.5, 1.5, 4, 2), 'L3': (.7, 5, .7, 1), 'L4a': (3, .5, .5, 4),
      'L4b': (2.5, .6, .6, 3.5), 'R1': (1, 5, 1, 1), 'R2': (4, .8, 3.5, 1), 'R3a': (.6, .6, 4, 1),
      'R3b': (.7, .5, 3, 1), 'R5': (.05, .05, .05, .05), 'CA1': (1, 2, 3, 1), 'CA2': (2, 1, 1.5, 2),
      'CI1': (1.5, .5, 2, 1), 'AG1': (2, 1, 1, 3), 'AG2': (1, 2.5, .5, 1), 'AN1': (.5, 1, 2.5, 1),
      'BG1': (30, 30, 30, 30)}
# id, ligand, receptor, pathway, agonist, antagonist, co_A, co_I (R cofactor/complex IDs).
LR = [('L1_R1', 'L1', 'R1', 'PA', '', '', '', ''),
      ('L2_R1', 'L2', 'R1', 'PA', 'AGx', '', '', ''),
      ('L3_R2', 'L3', 'R2', 'PB', '', 'AN', '', 'CI'),
      ('L4_R3', 'L4', 'R3', 'PC', '', '', 'CA', ''),
      ('L1_R5', 'L1', 'R5', 'PB', '', '', '', ''),
      ('L2_R2', 'L2', 'R2', 'PC', 'AG1s', 'AN', 'CA1s', 'CI')]
COMPLEX = {'L4': ['L4a', 'L4b'], 'R3': ['R3a', 'R3b']}
COFACTOR = {'AGx': ['AG1', 'AG2'], 'AG1s': ['AG1'], 'AN': ['AN1'], 'CI': ['CI1'],
            'CA': ['CA1', 'CA2'], 'CA1s': ['CA1']}
TRIMEAN_CASES = [[0.3], [0.1, 0.7], [0.0, 0.0, 0.0, 1.0], [1, 2, 3, 4, 5], [2, 2, 2, 5, 5, 9],
                 [0.0] * 5, [0, 0, 0, 0, 0.25, 0.5], [0.9, 0.1, 0.4, 0.4, 0.7, 0.3, 0.2],
                 [3, 1, 3, 3, 1, 2, 2, 3], None]

R_SCRIPT = r'''
suppressPackageStartupMessages({library(Matrix); library(CellChat)})
rd <- function(f, n) readBin(f, "double", n = n, size = 8, endian = "little")
wd <- function(x, f) writeBin(as.double(x), f, size = 8, endian = "little")
genes <- readLines("genes.txt"); cells <- readLines("cells.txt"); labels <- readLines("labels.txt")
nb <- as.integer(commandArgs(TRUE)); seedA <- nb[1]; seedB <- nb[2]; nbootA <- nb[3]; nbootB <- nb[4]
x <- matrix(rd("x.bin", length(genes) * length(cells)), nrow = length(genes),
            dimnames = list(genes, cells))
sha <- packageDescription("CellChat")$RemoteSha
writeLines(c(as.character(packageVersion("CellChat")), if (is.null(sha)) "NA" else sha,
             as.character(any(grepl("fquantile", deparse(CellChat:::triMean), fixed = TRUE))),
             R.version$major, R.version$minor), "versions.txt")
# triMean edge cases
lens <- as.integer(readLines("trimean_lengths.txt")); v <- rd("trimean_values.bin", sum(lens))
ends <- cumsum(lens)
wd(sapply(seq_along(lens), function(i) CellChat:::triMean(v[(ends[i] - lens[i] + 1):ends[i]])),
   "trimean_r.bin")
lr <- read.delim("lr.tsv", colClasses = "character", na.strings = character(0))
rownames(lr) <- lr$interaction_name; lr$annotation <- "Secreted Signaling"
cx <- read.delim("complex.tsv", colClasses = "character", na.strings = character(0), row.names = 1)
cf <- read.delim("cofactor.tsv", colClasses = "character", na.strings = character(0), row.names = 1)
meta <- data.frame(labels = labels, row.names = cells)
make <- function() {
  obj <- createCellChat(object = as(x, "dgCMatrix"), meta = meta, group.by = "labels")
  obj@DB <- list(interaction = lr, complex = cx, cofactor = cf, geneInfo = data.frame(Symbol = genes))
  obj@data.signaling <- obj@data
  obj@LR$LRsig <- lr
  obj
}
lev <- levels(make()@idents); writeLines(lev, "levels.txt")
group <- factor(labels, levels = lev)
data.use <- x / max(x)
avg <- function(f) { a <- aggregate(t(data.use), list(group), FUN = f); t(a[, -1]) }
wd(avg(CellChat:::triMean), "avg_trimean.bin")
wd(avg(function(z) mean(z, trim = 0, na.rm = TRUE)), "avg_mean.bin")
perm <- function(seed, nboot) { set.seed(seed); replicate(nboot, sample.int(length(cells), size = length(cells))) }
writeBin(as.integer(perm(seedA, nbootA)), "perm_a.bin", size = 4, endian = "little")
writeBin(as.integer(perm(seedB, nbootB)), "perm_b.bin", size = 4, endian = "little")

a <- computeCommunProb(make(), type = "triMean", raw.use = TRUE, population.size = FALSE,
                       nboot = nbootA, seed.use = seedA, Kh = 0.5, n = 1)
stopifnot(identical(dimnames(a@net$prob)[[1]], lev), identical(dimnames(a@net$prob)[[3]], rownames(lr)))
wd(a@net$prob, "a_prob.bin"); wd(a@net$pval, "a_pval.bin")
a <- filterCommunication(a, min.cells = 10)
wd(a@net$prob, "a_prob_filtered.bin")
a <- computeCommunProbPathway(a, thresh = 0.05)
writeLines(a@net$LRs, "a_lrs.txt"); writeLines(a@netP$pathways, "a_pathways.txt")
wd(a@netP$prob, "a_netp.bin")
a <- aggregateNet(a, thresh = 0.05)
wd(a@net$count, "a_count.bin"); wd(a@net$weight, "a_weight.bin")

b <- computeCommunProb(make(), type = "truncatedMean", trim = 0, raw.use = TRUE, population.size = TRUE,
                       nboot = nbootB, seed.use = seedB, Kh = 0.5, n = 1)
wd(b@net$prob, "b_prob.bin"); wd(b@net$pval, "b_pval.bin")
b <- computeCommunProbPathway(b, thresh = 0.05)
writeLines(b@netP$pathways, "b_pathways.txt"); wd(b@netP$prob, "b_netp.bin")
b <- aggregateNet(b, thresh = 0.05)
wd(b@net$count, "b_count.bin"); wd(b@net$weight, "b_weight.bin")
'''


def _trimean_cases():
    rng = np.random.default_rng(SEED + 1)
    out = []
    for case in TRIMEAN_CASES:
        out.append(np.asarray(rng.gamma(1.5, size=101) * (rng.random(101) > 0.3) if case is None
                              else case, dtype=np.float64))
    return out


def _synthetic():
    rng = np.random.default_rng(SEED)
    labels = np.repeat(list(GROUP_SIZES), list(GROUP_SIZES.values()))
    labels = labels[rng.permutation(len(labels))]
    gidx = np.array([list(GROUP_SIZES).index(g) for g in labels])
    mu = np.array([MU[g] for g in GENES], dtype=float)[:, gidx]          # genes x cells
    size = rng.lognormal(0.0, 0.3, len(labels))
    counts = rng.poisson(mu * size)
    # Continuous normalized values (cell-specific size factors); zeros stay zero.
    x = np.log1p(counts / size)
    return x, labels


def _resource():
    rows = []
    for iid, lig, rec, pw, ag, an, co_a, co_i in LR:
        rows.append(dict(interaction_id=iid, ligand=lig, receptor=rec, pathway_name=pw,
                         ligand_subunits='|'.join(COMPLEX.get(lig, [])),
                         receptor_subunits='|'.join(COMPLEX.get(rec, [])),
                         agonist='|'.join(COFACTOR.get(ag, [])), antagonist='|'.join(COFACTOR.get(an, [])),
                         co_A_receptor='|'.join(COFACTOR.get(co_a, [])),
                         co_I_receptor='|'.join(COFACTOR.get(co_i, []))))
    return pd.DataFrame(rows)


def _write_inputs(work, x, labels, cells):
    (work / 'genes.txt').write_text('\n'.join(GENES) + '\n')
    (work / 'cells.txt').write_text('\n'.join(cells) + '\n')
    (work / 'labels.txt').write_text('\n'.join(labels) + '\n')
    # R fills column-major: write the transpose so that R sees genes x cells.
    np.ascontiguousarray(x.T).astype('<f8').tofile(work / 'x.bin')
    cases = _trimean_cases()
    (work / 'trimean_lengths.txt').write_text('\n'.join(str(len(c)) for c in cases) + '\n')
    np.concatenate(cases).astype('<f8').tofile(work / 'trimean_values.bin')
    pd.DataFrame([dict(interaction_name=i, pathway_name=p, ligand=l, receptor=r, agonist=ag,
                       antagonist=an, co_A_receptor=ca, co_I_receptor=ci)
                  for i, l, r, p, ag, an, ca, ci in LR]).to_csv(work / 'lr.tsv', sep='\t', index=False)
    pd.DataFrame({k: v + [''] * (3 - len(v)) for k, v in COMPLEX.items()},
                 index=['subunit_1', 'subunit_2', 'subunit_3']).T.to_csv(work / 'complex.tsv', sep='\t')
    pd.DataFrame({k: v + [''] * (2 - len(v)) for k, v in COFACTOR.items()},
                 index=['cofactor1', 'cofactor2']).T.to_csv(work / 'cofactor.tsv', sep='\t')


class _InjectedPermutations:
    """Stands in for ``np.random.default_rng``: returns R's permutation columns (0-based)."""

    def __init__(self, perm):
        self.perm, self.column = perm, 0

    def __call__(self, seed):
        return self

    def permutation(self, n):
        assert n == self.perm.shape[0]
        out = self.perm[:, self.column].copy()
        self.column += 1
        return out


def _run_port(adata, *, perm=None, **kwargs):
    if perm is None:
        return cc.infer_cellchat_communication(adata, **kwargs)
    fake = _InjectedPermutations(perm)
    with mock.patch.object(np.random, 'default_rng', fake):
        result = cc.infer_cellchat_communication(adata, **kwargs)
    assert fake.column == perm.shape[1]
    return result


def _array(result, column, levels):
    """Port interactions as an R-ordered [source, target, interaction] array."""
    # scTidy's public table names the raw permutation p ``p_value``; this
    # comparison asks for R's own column name ``pvalue``.
    column = {'pvalue': 'p_value'}.get(column, column)
    t = result['interactions'].set_index(['source', 'target', 'interaction_id'])[column]
    out = np.empty((len(levels), len(levels), len(LR)), dtype=t.dtype)
    for k, (iid, *_rest) in enumerate(LR):
        for i, s in enumerate(levels):
            for j, u in enumerate(levels):
                out[i, j, k] = t[(s, u, iid)]
    return out


@pytest.fixture(scope='module')
def oracle(tmp_path_factory):
    x, labels = _synthetic()
    cells = [f'c{i:03d}' for i in range(x.shape[1])]
    work = tmp_path_factory.mktemp('cellchat_oracle')
    _write_inputs(work, x, labels, cells)
    (work / 'oracle.R').write_text(R_SCRIPT)
    env = _paths.r_env()
    env.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    proc = subprocess.run([RSCRIPT, '--vanilla', 'oracle.R', str(SEED_A), str(SEED_B), str(NBOOT_A),
                           str(NBOOT_B)], cwd=work, env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-3000:]

    levels = (work / 'levels.txt').read_text().split()
    ng, nlr, nc = len(levels), len(LR), len(cells)

    def rbin(name, shape):
        return np.fromfile(work / name, dtype='<f8').reshape(shape, order='F')

    def rperm(name, nboot):
        return np.fromfile(work / name, dtype='<i4').reshape((nc, nboot), order='F').astype(np.intp) - 1

    a = ad.AnnData(np.ascontiguousarray(x.T), obs=pd.DataFrame({'labels': labels}, index=cells),
                   var=pd.DataFrame(index=GENES))
    a.uns['sctidy'] = {'sources': {'X': {'kind': 'log1p_normalized'}}}
    common = dict(source='X', groupby='labels', species='human', resource=_resource(), kh=KH,
                  hill_n=HILL_N, threshold=THRESH)
    perm_a, perm_b = rperm('perm_a.bin', NBOOT_A), rperm('perm_b.bin', NBOOT_B)
    # R case a uses population.size = FALSE.
    py_a = _run_port(a, perm=perm_a, n_boot=NBOOT_A, random_seed=SEED_A, aggregator='triMean',
                     min_cells_per_group=MIN_CELLS, population_size=False, **common)
    py_b = _run_port(a, perm=perm_b, n_boot=NBOOT_B, random_seed=SEED_B, aggregator='mean',
                     population_size=True, **common)
    py_native = _run_port(a, n_boot=NBOOT_A, random_seed=SEED_PY, aggregator='triMean',
                          min_cells_per_group=MIN_CELLS, population_size=False, **common)
    r_pathways_a = (work / 'a_pathways.txt').read_text().split()
    r_pathways_b = (work / 'b_pathways.txt').read_text().split()
    return dict(
        x=x, labels=labels, levels=levels, work=work, adata=a, perm_a=perm_a, perm_b=perm_b,
        py_a=py_a, py_b=py_b, py_native=py_native,
        versions=(work / 'versions.txt').read_text().split(),
        trimean_r=np.fromfile(work / 'trimean_r.bin', dtype='<f8'),
        avg_trimean=rbin('avg_trimean.bin', (len(GENES), ng)), avg_mean=rbin('avg_mean.bin', (len(GENES), ng)),
        a_prob=rbin('a_prob.bin', (ng, ng, nlr)), a_pval=rbin('a_pval.bin', (ng, ng, nlr)),
        a_prob_filtered=rbin('a_prob_filtered.bin', (ng, ng, nlr)),
        a_lrs=(work / 'a_lrs.txt').read_text().split(), a_pathways=r_pathways_a,
        a_netp=rbin('a_netp.bin', (ng, ng, len(r_pathways_a))),
        a_count=rbin('a_count.bin', (ng, ng)), a_weight=rbin('a_weight.bin', (ng, ng)),
        b_prob=rbin('b_prob.bin', (ng, ng, nlr)), b_pval=rbin('b_pval.bin', (ng, ng, nlr)),
        b_pathways=r_pathways_b, b_netp=rbin('b_netp.bin', (ng, ng, len(r_pathways_b))),
        b_count=rbin('b_count.bin', (ng, ng)), b_weight=rbin('b_weight.bin', (ng, ng)))


def test_reference_version(oracle):
    version, sha, fquantile, major, minor = oracle['versions']
    # 75253cd tarball install: no RemoteSha; its triMean is the collapse::fquantile one
    assert (version, sha, fquantile) == ('2.2.0.9001', 'NA', 'TRUE')
    assert (major, minor) == ('4', '6.2')
    assert oracle['py_a']['provenance']['cellchat_source_commit'] == cc._CELLCHAT_COMMIT


def test_design_preconditions(oracle):
    # Synthetic design, not compared outcomes: the 8-cell group is filtered, the
    # background gene holds the global maximum, and L1_R5 is zero everywhere.
    assert sorted(oracle['levels']) == sorted(GROUP_SIZES)
    assert np.argmax(oracle['x'].max(axis=1)) == GENES.index('BG1')
    k = [row[0] for row in LR].index('L1_R5')
    assert (oracle['a_prob'][:, :, k] == 0).all()
    assert ((oracle['a_prob'] > 0).sum(axis=(0, 1)) > 0).sum() == len(LR) - 1


def test_trimean_quantile_type7(oracle):
    got = np.array([cc._tri_mean(c) for c in _trimean_cases()])
    np.testing.assert_allclose(got, oracle['trimean_r'], rtol=RTOL, atol=0)
    assert got[5] == 0 and oracle['trimean_r'][5] == 0


@pytest.mark.parametrize('aggregator,key', [('triMean', 'avg_trimean'), ('mean', 'avg_mean')])
def test_group_averages(oracle, aggregator, key):
    x, labels, levels = oracle['x'], oracle['labels'], oracle['levels']
    got = cc._group_average(x.T / x.max(), labels, pd.Index(levels), aggregator).T
    np.testing.assert_allclose(got, oracle[key], rtol=RTOL, atol=0)


@pytest.mark.parametrize('run', ['a', 'b'])
def test_communication_probability(oracle, run):
    got = _array(oracle[f'py_{run}'], 'prob', oracle['levels'])
    expected = oracle[f'{run}_prob_filtered' if run == 'a' else 'b_prob']
    np.testing.assert_array_equal(got == 0, expected == 0)
    np.testing.assert_allclose(got, expected, rtol=RTOL, atol=0)
    if run == 'a':
        # Unfiltered probabilities on the retained groups match too.
        keep = [i for i, g in enumerate(oracle['levels']) if GROUP_SIZES[g] > MIN_CELLS]
        np.testing.assert_allclose(got[np.ix_(keep, keep)], oracle['a_prob'][np.ix_(keep, keep)],
                                   rtol=RTOL, atol=0)


@pytest.mark.parametrize('run,aggregator', [('a', 'triMean'), ('b', 'mean')])
def test_permutation_gap_precondition(oracle, run, aggregator):
    x, labels, levels = oracle['x'], oracle['labels'], pd.Index(oracle['levels'])
    r = cc.validate_resource(_resource())
    needed = sorted({g for _, row in r.iterrows() for g in
                     cc._components(row, 'ligand') + cc._components(row, 'receptor')
                     + row.agonist + row.antagonist + row.co_A_receptor + row.co_I_receptor})
    sub = x[[GENES.index(g) for g in needed]].T / x.max()
    local = {g: i for i, g in enumerate(needed)}
    obs = [cc._score(cc._group_average(sub, labels, levels, aggregator), row, local, KH, HILL_N)
           for _, row in r.iterrows()]
    perm, gap = oracle[f'perm_{run}'], np.inf
    for b in range(perm.shape[1]):
        boot = cc._group_average(sub, labels[perm[:, b]], levels, aggregator)
        for i, (_, row) in enumerate(r.iterrows()):
            nz = obs[i] > 0
            if nz.any():
                s = cc._score(boot, row, local, KH, HILL_N)
                gap = min(gap, float(np.min(np.abs(s[nz] - obs[i][nz]) / obs[i][nz])))
    # Population weights multiply observed and permuted scores alike (relative gap unchanged).
    assert gap > 1e-9, gap


@pytest.mark.parametrize('run', ['a', 'b'])
def test_pvalues_exact_with_r_permutations(oracle, run):
    py = oracle[f'py_{run}']
    np.testing.assert_array_equal(_array(py, 'pvalue', oracle['levels']), oracle[f'{run}_pval'])
    prob = oracle['a_prob_filtered'] if run == 'a' else oracle['b_prob']
    expected_sig = (prob > 0) & (oracle[f'{run}_pval'] < THRESH)
    np.testing.assert_array_equal(_array(py, 'significant', oracle['levels']), expected_sig)
    assert expected_sig.any() and (~expected_sig).any()


@pytest.mark.parametrize('run', ['a', 'b'])
def test_pathways_and_network(oracle, run):
    py, levels = oracle[f'py_{run}'], oracle['levels']
    pw = py['pathways'].set_index(['source', 'target', 'pathway_name']).prob
    r_pathways, netp = oracle[f'{run}_pathways'], oracle[f'{run}_netp']
    assert r_pathways
    for k, name in enumerate(r_pathways):
        got = np.array([[pw[(s, t, name)] for t in levels] for s in levels])
        np.testing.assert_allclose(got, netp[:, :, k], rtol=RTOL, atol=0)
    others = pw[~pw.index.get_level_values('pathway_name').isin(r_pathways)]
    assert (others == 0).all()
    net = py['network'].set_index(['source', 'target'])
    count = np.array([[net.loc[(s, t), 'count'] for t in levels] for s in levels])
    weight = np.array([[net.loc[(s, t), 'weight'] for t in levels] for s in levels])
    np.testing.assert_array_equal(count, oracle[f'{run}_count'])
    np.testing.assert_allclose(weight, oracle[f'{run}_weight'], rtol=RTOL, atol=0)
    if run == 'a':
        inter = py['interactions']
        kept = inter.loc[(inter.prob > 0) & (inter.p_value <= THRESH), 'interaction_id']
        assert set(kept) == set(oracle['a_lrs'])


def test_pvalues_numpy_rng_within_monte_carlo_bound(oracle):
    levels, b = oracle['levels'], NBOOT_A
    p_py = _array(oracle['py_native'], 'pvalue', levels)
    p_r = oracle['a_pval']
    pbar = (p_py + p_r) / 2
    bound = 5 * np.sqrt(2 * pbar * (1 - pbar) / b) + 2 / b
    assert (np.abs(p_py - p_r) <= bound).all(), float(np.max(np.abs(p_py - p_r) - bound))
    band = 5 * np.sqrt(2 * THRESH * (1 - THRESH) / b) + 2 / b
    outside = np.abs(p_r - THRESH) > band
    expected_sig = (oracle['a_prob_filtered'] > 0) & (p_r < THRESH)
    got_sig = _array(oracle['py_native'], 'significant', levels)
    np.testing.assert_array_equal(got_sig[outside], expected_sig[outside])
    assert outside.sum() >= 0.75 * outside.size
