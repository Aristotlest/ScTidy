"""Synthetic ground truth for the scTidy Monocle 2 extension tests (not an R oracle).

``tree`` draws negative-binomial counts along a known two-bifurcation tree:
trunk -> {A, B}, B -> {B1, B2}; each segment has its own ramping gene program.
``noise`` has the same shape but constant means (no trajectory signal).
Trajectories are cached per process because DDRTree is the slow step.
"""
from functools import lru_cache

import numpy as np
import pandas as pd

TRAJECTORY_KWARGS = dict(min_cells=5, dimensions=3)


def dispersion(mu):
    return 0.2 + 1.0 / mu


def tree(seed=1, n=50, gp=15, amp=30):
    rng = np.random.default_rng(seed)
    seg = {'trunk': (0, 1), 'A': (1, 2), 'B': (1, 2), 'B1': (2, 3), 'B2': (2, 3)}
    lab = np.repeat(list(seg), n)
    t = np.concatenate([np.linspace(*seg[s], n) for s in seg])
    prog = {'trunk': ['trunk'], 'A': ['A'], 'B': ['B'], 'B1': ['B', 'B1'], 'B2': ['B', 'B2']}
    mu = [2 + amp * (lab == 'trunk') * (1 - t)] * gp
    for g in ['A', 'B', 'B1', 'B2']:
        on = np.array([g in prog[label] for label in lab])
        mu += [2 + amp * on * np.clip(t - seg[g][0], 0, 1)] * gp
    mu = np.vstack(mu)
    x = rng.negative_binomial(5., 5. / (5. + mu))
    ids = [f'c{i}' for i in range(len(t))]
    return (pd.DataFrame(x, index=[f'g{i}' for i in range(len(mu))], columns=ids),
            pd.DataFrame({'celltype': lab, 'true_t': t}, index=ids))


def noise(seed=0):
    counts, meta = tree()
    rng = np.random.default_rng(seed)
    values = rng.negative_binomial(5., 5. / (5. + np.full(counts.shape, 8.)))
    return pd.DataFrame(values, index=counts.index, columns=counts.columns), meta


@lru_cache(maxsize=None)
def clean_trajectory():
    """Rooted at the State holding most trunk cells (replicated BEAM needs a root-State leaf)."""
    from sctidy.trajectory.monocle2_trajectory import fit_monocle2_trajectory
    counts, meta = tree()
    genes = list(counts.index)
    first = fit_monocle2_trajectory(counts, meta, ordering_genes=genes, **TRAJECTORY_KWARGS)
    root_state = pd.crosstab(first['cells'].State, first['cells'].celltype)['trunk'].idxmax()
    result = fit_monocle2_trajectory(counts, meta, ordering_genes=genes, root_state=root_state,
                                     **TRAJECTORY_KWARGS)
    return counts, meta, result


@lru_cache(maxsize=None)
def noise_trajectory():
    from sctidy.trajectory.monocle2_trajectory import fit_monocle2_trajectory
    counts, meta = noise()
    result = fit_monocle2_trajectory(counts, meta, ordering_genes=list(counts.index), **TRAJECTORY_KWARGS)
    return counts, meta, result


@lru_cache(maxsize=None)
def stability(kind, n_resamples=6):
    from sctidy.trajectory.monocle2_ext_stability import assess_monocle2_trajectory_stability
    counts, meta, result = clean_trajectory() if kind == 'clean' else noise_trajectory()
    return assess_monocle2_trajectory_stability(counts, meta, result, n_resamples=n_resamples,
                                                trajectory_kwargs=TRAJECTORY_KWARGS)
