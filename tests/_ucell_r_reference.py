"""Dense reference of R UCell 2.15 scoring semantics for small synthetic tests.

Mirrors UCell:::data_to_ranks_data_table (dense data.table::frankv with
order=-1, so zero ties receive their block rank) and UCell:::u_stat (ranks
>= maxRank capped at maxRank; imputed missing genes count as maxRank).
Signature parsing follows the vendored backend (terminal +/- direction).
"""
import numpy as np
from scipy.stats import rankdata


def dense_matrix(x):
    return np.asarray(x.toarray() if hasattr(x, 'toarray') else x, dtype=float)


def r_rank_matrix(x, max_rank, ties):
    """Genes x cells ranks as stored by the backend: ranks > max_rank -> 0."""
    ranks = np.vstack([rankdata(-row, method=ties) for row in dense_matrix(x)]).T
    ranks[ranks > max_rank] = 0
    return ranks


def r_ucell_scores(x, genes, signatures, max_rank, ties='average', missing='impute', w_neg=1.0):
    ranks = np.vstack([rankdata(-row, method=ties) for row in dense_matrix(x)])
    ranks = np.minimum(ranks, max_rank)
    index = {g: i for i, g in enumerate(genes)}

    def u(gs):
        present = [index[g] for g in gs if g in index]
        n_missing = 0 if missing == 'skip' else len(gs) - len(present)
        size = len(present) + n_missing
        smin = size * (size + 1) / 2
        if size * max_rank == smin:
            return np.zeros(len(ranks))
        total = n_missing * max_rank + ranks[:, present].sum(axis=1)
        return 1 - (total - smin) / (size * max_rank - smin)

    out = {}
    for name, sig in signatures.items():
        pos = [g[:-1] if g.endswith('+') else g for g in sig if not g.endswith('-')]
        neg = [g[:-1] for g in sig if g.endswith('-')]
        out[name] = np.maximum(u(pos) - w_neg * u(neg), 0)
    return out
