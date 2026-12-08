"""Synthetic fixtures for the black-box SoupX oracle (SPEC 3.2: R1, R2)."""
import numpy as np
import pandas as pd
import anndata as ad
from scipy import sparse


def fixture_r1():
    """Fixture of the scTidy test file A: 8 droplets, 2 captures."""
    x = np.array([[8, 2, 0], [2, 8, 0], [1, 9, 0], [9, 1, 0],
                  [1, 19, 0], [9, 11, 0], [18, 2, 0], [2, 18, 0]])
    raw = ad.AnnData(sparse.csr_matrix(x.astype(float)),
                     obs=pd.DataFrame({'capture': ['A'] * 2 + ['B'] * 2 + ['A'] * 2 + ['B'] * 2,
                                       'cluster': ['k'] * 8},
                                      index=['e1', 'e2', 'e3', 'e4', 'c1', 'c2', 'c3', 'c4']),
                     var=pd.DataFrame(index=['g1', 'g2', 'zero']))
    cells = raw[['c1', 'c2', 'c3', 'c4']].copy()
    return raw, cells, {'A': 0.1, 'B': 0.2}


def fixture_r2(seed=20261123, rhos=(0.05, 0.15), n_genes=2000, n_empty=5000,
               n_clusters=6, cells_per_cluster=100, n_markers=20, sigma=3.0, marker_level=4e-3):
    """Seeded synthetic: per capture, empties (1-50 UMI) from the ambient profile plus
    600 cells in 6 clusters with 20 private marker genes each; totals 1000-5000; true rho
    added as Poisson ambient counts."""
    rng = np.random.default_rng(seed)
    genes = [f'G{i:04d}' for i in range(n_genes)]
    base = rng.lognormal(0.0, sigma, n_genes)
    marker_idx = np.arange(n_clusters * n_markers).reshape(n_clusters, n_markers)
    base[marker_idx.ravel()] = 0.0
    base /= base.sum()
    endo = np.empty((n_clusters, n_genes))
    for k in range(n_clusters):
        p = base * (1 - n_markers * marker_level)
        p[marker_idx[k]] = marker_level
        endo[k] = p / p.sum()
    ambient = endo.mean(axis=0)
    blocks, caps, clusters, ids = [], [], [], []
    for ci, rho in enumerate(rhos):
        cap = f'cap{ci}'
        totals = rng.integers(1, 51, n_empty)
        empty = np.vstack([rng.multinomial(t, ambient) for t in totals])
        blocks.append(empty); caps += [cap] * n_empty; clusters += ['empty'] * n_empty
        ids += [f'{cap}_e{i}' for i in range(n_empty)]
        for k in range(n_clusters):
            n = rng.integers(1000, 5001, cells_per_cluster).astype(float)
            mu = (1 - rho) * n[:, None] * endo[k][None, :] + rho * n[:, None] * ambient[None, :]
            blocks.append(rng.poisson(mu)); caps += [cap] * cells_per_cluster
            clusters += [f'k{k}'] * cells_per_cluster
            ids += [f'{cap}_k{k}_{i}' for i in range(cells_per_cluster)]
    raw = ad.AnnData(sparse.csr_matrix(np.vstack(blocks).astype(float)),
                     obs=pd.DataFrame({'capture': caps, 'cluster': clusters}, index=ids),
                     var=pd.DataFrame(index=genes))
    cells = raw[raw.obs.cluster.to_numpy() != 'empty'].copy()
    return raw, cells, {f'cap{i}': r for i, r in enumerate(rhos)}
