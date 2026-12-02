"""Local preranked GSEA using GSEApy's tested permutation kernel."""
from __future__ import annotations

import math
import numbers
import warnings

import numpy as np
import pandas as pd

from sctidy.overrepresentation import _gene_sets
from sctidy._threads import SKIP_PACKAGE_FRAMES, require_single_thread, single_threaded


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")


class _ExactIdPrerank:
    """Disable GSEApy's uppercase heuristic while retaining its algorithm."""
    def check_uppercase(self, gene_list):
        return True


@single_threaded
def run_preranked_gsea(
    ranking,
    *,
    gene_sets,
    min_gene_set_size=15,
    max_gene_set_size=500,
    n_permutations=1000,
    weight=1.0,
    random_seed=42,
    n_jobs=1,
):
    """Run local preranked GSEA and return GSEApy's native result table.

    ``n_jobs``: only 1 is supported in this release.

    Parameters
    ----------
    ranking : required
        pandas Series of finite real scores indexed by unique, nonblank string gene IDs; at least
        two genes and one nonzero score.
    gene_sets : required
        Mapping of term to gene IDs, or a local GMT file path.
    min_gene_set_size : default 15
        Positive integer minimum number of gene-set genes present in the ranking.
    max_gene_set_size : default 500
        Integer maximum number of gene-set genes present in the ranking (>= ``min_gene_set_size``).
    n_permutations : default 1000
        Positive integer number of GSEApy permutations.
    weight : default 1.0
        Finite nonnegative exponent applied to absolute ranking scores (GSEApy ``weight``).
    random_seed : default 42
        Integer in [0, 2**64 - 1] passed to GSEApy as ``seed``.
    n_jobs : default 1
        Only 1 is supported in this release.

    Returns
    -------
    GSEApy's native result table (``res2d``), as a copied DataFrame.

    Examples
    --------
    >>> from sctidy.preranked_gsea import run_preranked_gsea
    >>> gsea_res = run_preranked_gsea(ranks, gene_sets=gene_sets, n_permutations=1000, random_seed=42)
    """
    if not isinstance(ranking, pd.Series):
        raise TypeError("ranking must be a pandas Series.")
    if len(ranking) < 2:
        raise ValueError("ranking must contain at least two genes.")
    ids = ranking.index
    if not ids.is_unique:
        raise ValueError("ranking index must contain unique gene IDs.")
    if any(not isinstance(gene, str) for gene in ids):
        raise TypeError("ranking index entries must be strings.")
    if any(not gene.strip() for gene in ids):
        raise ValueError("ranking index entries must not be blank.")
    raw_values = ranking.to_numpy()
    for value in raw_values:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
            raise TypeError("ranking values must be finite real numbers, not booleans.")
        if not math.isfinite(value):
            raise ValueError("ranking values must be finite.")
    values = np.asarray(raw_values, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("ranking values must be finite after float64 conversion.")
    if not values.any():
        raise ValueError("ranking must contain at least one nonzero score.")
    _positive_int(min_gene_set_size, "min_gene_set_size")
    if isinstance(max_gene_set_size, bool) or not isinstance(max_gene_set_size, int) or max_gene_set_size < min_gene_set_size:
        raise ValueError("max_gene_set_size must be an integer >= min_gene_set_size.")
    _positive_int(n_permutations, "n_permutations")
    n_jobs = require_single_thread(n_jobs, "n_jobs")
    if isinstance(weight, bool) or not isinstance(weight, numbers.Real) or not math.isfinite(weight) or weight < 0:
        raise ValueError("weight must be a finite nonnegative real number.")
    if isinstance(random_seed, bool) or not isinstance(random_seed, int) or not 0 <= random_seed <= 2**64 - 1:
        raise ValueError("random_seed must be an integer in [0, 2**64 - 1].")

    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        powered = np.abs(values) ** weight
    if not np.isfinite(powered).all() or np.any((values != 0) & (powered == 0)):
        raise ValueError("weight produces unsafe powered ranking values.")
    if not np.isfinite(powered.sum(dtype=np.float64)):
        raise ValueError("weight produces a non-finite sum of powered ranking values.")
    if len(set(values.tolist())) < len(values):
        warnings.warn("Ranking contains tied scores; original order is preserved.", UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
    ordered = pd.Series(values.copy(), index=ranking.index).sort_values(ascending=False, kind="stable")
    ids_ordered = list(ordered.index)
    rank_ids = set(ids_ordered)
    eligible = {}
    for term, genes in _gene_sets(gene_sets).items():
        matched = list(dict.fromkeys(gene for gene in genes if gene in rank_ids))
        if min_gene_set_size <= len(matched) <= max_gene_set_size and len(matched) < len(ids_ordered):
            eligible[term] = matched
    if not eligible:
        raise ValueError("No gene sets meet size bounds after intersection with ranking.")
    if weight > 0:
        for term, matched in eligible.items():
            hit_mask = ordered.index.isin(matched)
            hit_power_sum = powered[np.argsort(-values, kind="stable")][hit_mask].sum(dtype=np.float64)
            if hit_power_sum == 0:
                raise ValueError(f"Gene set {term!r} has zero powered hit weight.")

    from gseapy.gsea import Prerank

    class _PrerankExact(_ExactIdPrerank, Prerank):
        pass

    runner = _PrerankExact(
        rnk=ordered.astype("float64"),
        gene_sets=eligible,
        min_size=min_gene_set_size,
        max_size=max_gene_set_size,
        permutation_num=n_permutations,
        weight=weight,
        method="permutation",
        ascending=None,
        threads=n_jobs,
        seed=random_seed,
        outdir=None,
        no_plot=True,
        verbose=False,
    )
    runner.run()
    return runner.res2d.copy()
