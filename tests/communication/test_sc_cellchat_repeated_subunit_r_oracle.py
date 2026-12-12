"""Repeated complex subunits against R CellChat (computeCommunProb).

CellChatDB 2.2.0 lists a subunit twice in two complexes (RA-ALDH1A1 = ALDH1A1, ALDH1A1;
Ach-CHAT_SLC10A4 = SLC10A4, SLC10A4, CHAT). R's computeExpr_complex takes the geometric mean
over every listed subunit row, so the repeat is weighted by its count. This compares the port's
communication probabilities with R on a synthetic design that uses one ligand complex {La, La}
and one receptor complex {Ra, Ra, Rb}, next to plain ligand-receptor pairs.
"""
import os
import subprocess

from tests import _paths
import anndata as ad
import numpy as np
import pandas as pd
import pytest

from sctidy.communication import cellchat as cc

RSCRIPT = _paths.RSCRIPT
pytestmark = pytest.mark.skipif(not os.path.exists(RSCRIPT), reason='reference Rscript missing')

RTOL = 1e-12
GENES = ['La', 'Ra', 'Rb', 'L2', 'R2', 'BG']
GROUPS = {'A': 40, 'B': 35, 'C': 30}
MU = {'La': (5, .6, 1.5), 'Ra': (.7, 4, 2), 'Rb': (1, 3, .5), 'L2': (.5, 4, 1), 'R2': (3, .6, 2), 'BG': (20, 20, 20)}
# id, ligand, receptor, pathway
LR = [('LX_RX', 'LX', 'RX', 'PX'), ('LX_R2', 'LX', 'R2', 'PX'), ('L2_RX', 'L2', 'RX', 'PY'),
      ('L2_R2', 'L2', 'R2', 'PY')]
COMPLEX = {'LX': ['La', 'La'], 'RX': ['Ra', 'Ra', 'Rb']}

R_SCRIPT = r'''
suppressPackageStartupMessages({library(Matrix); library(CellChat)})
genes <- readLines("genes.txt"); cells <- readLines("cells.txt"); labels <- readLines("labels.txt")
x <- matrix(readBin("x.bin", "double", n = length(genes) * length(cells), size = 8, endian = "little"),
            nrow = length(genes), dimnames = list(genes, cells))
lr <- read.delim("lr.tsv", colClasses = "character", na.strings = character(0))
rownames(lr) <- lr$interaction_name; lr$annotation <- "Secreted Signaling"
cx <- read.delim("complex.tsv", colClasses = "character", na.strings = character(0), row.names = 1)
cf <- data.frame(cofactor1 = character(0))
obj <- createCellChat(object = as(x, "dgCMatrix"), meta = data.frame(labels = labels, row.names = cells),
                      group.by = "labels")
obj@DB <- list(interaction = lr, complex = cx, cofactor = cf, geneInfo = data.frame(Symbol = genes))
obj@data.signaling <- obj@data; obj@LR$LRsig <- lr
obj <- computeCommunProb(obj, type = "triMean", raw.use = TRUE, population.size = FALSE, nboot = 20,
                         seed.use = 1, Kh = 0.5, n = 1)
writeLines(levels(obj@idents), "levels.txt")
writeBin(as.double(obj@net$prob), "prob.bin", size = 8, endian = "little")
'''


@pytest.fixture(scope='module')
def oracle(tmp_path_factory):
    rng = np.random.default_rng(20261209)
    labels = np.repeat(list(GROUPS), list(GROUPS.values()))[rng.permutation(sum(GROUPS.values()))]
    gidx = np.array([list(GROUPS).index(g) for g in labels])
    mu = np.array([MU[g] for g in GENES], dtype=float)[:, gidx]
    size = rng.lognormal(0, .3, len(labels))
    x = np.log1p(rng.poisson(mu * size) / size)                       # genes x cells
    cells = [f'c{i:03d}' for i in range(x.shape[1])]
    work = tmp_path_factory.mktemp('cellchat_repeated')
    (work / 'genes.txt').write_text('\n'.join(GENES) + '\n')
    (work / 'cells.txt').write_text('\n'.join(cells) + '\n')
    (work / 'labels.txt').write_text('\n'.join(labels) + '\n')
    np.ascontiguousarray(x.T).astype('<f8').tofile(work / 'x.bin')
    pd.DataFrame([dict(interaction_name=i, pathway_name=p, ligand=l, receptor=r, agonist='', antagonist='',
                       co_A_receptor='', co_I_receptor='') for i, l, r, p in LR]).to_csv(work / 'lr.tsv', sep='\t', index=False)
    pd.DataFrame({k: v + [''] * (3 - len(v)) for k, v in COMPLEX.items()},
                 index=['subunit_1', 'subunit_2', 'subunit_3']).T.to_csv(work / 'complex.tsv', sep='\t')
    (work / 'oracle.R').write_text(R_SCRIPT)
    env = _paths.r_env(); env.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    proc = subprocess.run([RSCRIPT, '--vanilla', 'oracle.R'], cwd=work, env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-3000:]
    levels = (work / 'levels.txt').read_text().split()
    prob = np.fromfile(work / 'prob.bin', dtype='<f8').reshape((len(levels), len(levels), len(LR)), order='F')
    a = ad.AnnData(np.ascontiguousarray(x.T), obs=pd.DataFrame({'labels': labels}, index=cells),
                   var=pd.DataFrame(index=GENES))
    a.uns['sctidy'] = {'sources': {'X': {'kind': 'log1p_normalized'}}}
    resource = pd.DataFrame([dict(interaction_id=i, ligand=l, receptor=r, pathway_name=p,
                                  ligand_subunits='|'.join(COMPLEX.get(l, [])),
                                  receptor_subunits='|'.join(COMPLEX.get(r, []))) for i, l, r, p in LR])
    return dict(levels=levels, prob=prob, adata=a, resource=resource, x=x, labels=labels)


def test_repeated_subunits_keep_multiplicity_in_resource(oracle):
    r = cc.validate_resource(oracle['resource'])
    assert r.loc[r.interaction_id.eq('LX_RX'), 'ligand_subunits'].item() == ['La', 'La']
    assert r.loc[r.interaction_id.eq('LX_RX'), 'receptor_subunits'].item() == ['Ra', 'Ra', 'Rb']
    bad = oracle['resource'].assign(agonist=['L2|L2', '', '', ''])
    with pytest.raises(ValueError, match='agonist contains duplicate entries'):
        cc.validate_resource(bad)


def test_repeated_subunit_probabilities_match_r(oracle):
    result = cc.infer_cellchat_communication(oracle['adata'], source='X', groupby='labels', species='human',
                                             resource=oracle['resource'], n_boot=20, aggregator='triMean',
                                             population_size=False, kh=.5, hill_n=1)
    t = result['interactions'].set_index(['source', 'target', 'interaction_id'])['prob']
    lv = oracle['levels']
    got = np.array([[[t[(s, u, i)] for i, *_ in LR] for u in lv] for s in lv])
    assert (oracle['prob'] > 0).sum() > 0
    np.testing.assert_allclose(got, oracle['prob'], rtol=RTOL, atol=0)
    # The repeat is weighted, not collapsed: {Ra, Ra, Rb} differs from the set {Ra, Rb}.
    collapsed = oracle['resource'].assign(receptor_subunits=['Ra|Rb', '', 'Ra|Rb', ''])
    other = cc.infer_cellchat_communication(oracle['adata'], source='X', groupby='labels', species='human',
                                            resource=collapsed, n_boot=20, aggregator='triMean',
                                            population_size=False, kh=.5, hill_n=1)
    u = other['interactions'].set_index(['source', 'target', 'interaction_id'])['prob']
    assert not np.isclose(t.xs('LX_RX', level=2).to_numpy(), u.xs('LX_RX', level=2).to_numpy(), rtol=1e-6).all()
