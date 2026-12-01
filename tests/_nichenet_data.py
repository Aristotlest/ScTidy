"""Synthetic expression and prior for the NicheNet tests (no real data)."""
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

FIXTURE = Path(__file__).resolve().parent / 'fixtures' / 'nichenet'
CELLTYPES = ('Bcell', 'Mono', 'Tcell')


def synthetic_prior():
    """The bundled synthetic prior as load_nichenet_prior returns it (without manifest)."""
    matrix = pd.read_csv(FIXTURE / 'ligand_target_matrix.csv', index_col=0, float_precision='round_trip')
    matrix.index = pd.Index(matrix.index.astype(object), dtype=object)
    matrix.columns = pd.Index(matrix.columns.astype(object), dtype=object)
    matrix.index.name = None
    lr_network = pd.read_csv(FIXTURE / 'lr_network.csv', dtype=str)
    lr_sig = pd.read_csv(FIXTURE / 'lr_sig.csv', dtype={'from': str, 'to': str},
                         float_precision='round_trip')
    gr = pd.DataFrame({'from': ['G010', 'G011', 'L01'], 'to': ['G011', 'G012', 'G001'],
                       'weight': [0.25, 0.125, 1.5]})
    return {'ligand_target_matrix': matrix, 'lr_network': lr_network,
            'weighted_networks': {'lr_sig': lr_sig, 'gr': gr}}


def synthetic_expression(n_per_group=60, seed=7):
    """Log1p-normalized AnnData: 3 cell types x 2 conditions, receiver Tcell responds to stim."""
    rng = np.random.default_rng(seed)
    targets = [f'G{i:03d}' for i in range(1, 151)]
    ligands = [f'L{i:02d}' for i in range(1, 11)] + ['HLA-Q']
    receptors = [f'R{i:02d}' for i in range(1, 9)]
    genes = targets + ligands + receptors + [f'N{i:02d}' for i in range(1, 21)]
    gi = {g: i for i, g in enumerate(genes)}
    celltype, condition = [], []
    for ct in CELLTYPES:
        for cond in ('ctrl', 'stim'):
            celltype += [ct] * n_per_group
            condition += [cond] * n_per_group
    celltype, condition = np.array(celltype), np.array(condition)
    n = celltype.size
    base = rng.gamma(0.6, 1.0, size=len(genes)) + 0.05
    mu = np.tile(base, (n, 1))
    t, stim = celltype == 'Tcell', condition == 'stim'
    mu[np.ix_(t & stim, [gi[g] for g in targets[:30]])] *= 4.0
    mu[np.ix_(t & stim, [gi[g] for g in targets[30:40]])] *= 0.25
    mu[np.ix_(t & stim, [gi[g] for g in targets[60:75]])] *= 2.5
    for ligand, rate in [('L01', 1.5), ('L02', 1.0), ('L03', 0.8), ('L04', 0.6), ('L05', 0.9),
                         ('L06', 0.5), ('L07', 0.01), ('L08', 0.7), ('L09', 0.4), ('L10', 0.6),
                         ('HLA-Q', 1.2)]:
        mu[:, gi[ligand]] = np.where(celltype == 'Tcell', 0.02, rate)
    mu[(celltype == 'Mono') & stim, gi['L01']] *= 3.0
    mu[(celltype == 'Bcell') & stim, gi['L03']] *= 0.3
    for receptor, rate in [('R01', 1.0), ('R02', 0.8), ('R03', 0.9), ('R04', 0.7), ('R05', 0.6),
                           ('R06', 0.5), ('R07', 0.01), ('R08', 0.8)]:
        mu[:, gi[receptor]] = np.where(t, rate, 0.05)
    counts = rng.poisson(mu).astype(np.float64)
    size = counts.sum(axis=1, keepdims=True)
    size[size == 0] = 1.0
    x = np.log1p(counts / size * 1e4)
    obs = pd.DataFrame({'celltype': pd.Categorical(celltype, categories=list(CELLTYPES)),
                        'condition': pd.Categorical(condition, categories=['ctrl', 'stim'])},
                       index=pd.Index([f'cell{i:04d}' for i in range(n)]))
    a = ad.AnnData(X=sparse.csr_matrix(x), obs=obs, var=pd.DataFrame(index=pd.Index(genes)))
    a.uns['sctidy'] = {'sources': {'X': {'kind': 'log1p_normalized'}}}
    return a
