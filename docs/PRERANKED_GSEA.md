# Preranked GSEA

`run_preranked_gsea(ranking, *, gene_sets, min_gene_set_size=15, max_gene_set_size=500, n_permutations=1000, weight=1.0, random_seed=42, n_jobs=1)` runs local preranked GSEA with GSEApy's permutation backend and returns its native pandas result table. No online database, ID conversion, or AnnData mutation is performed.

`ranking` must be a pandas Series with unique, non-empty string IDs and finite real non-boolean scores. Numeric object Series are accepted and converted to float64 before backend use. Scores are sorted descending stably; ties preserve original order and emit a warning. Gene sets may be a local mapping or GMT path; exact IDs are intersected with the ranking, and only terms meeting size bounds and smaller than the ranking are tested.

`weight` must be a finite nonnegative real. For positive weight, each eligible term must have nonzero total powered hit weight. Inputs whose absolute scores raised to `weight` overflow, underflow from nonzero to zero, or have a non-finite total are rejected before invoking GSEApy; rankings/weights are never silently altered. `random_seed` must be an integer in `[0, 2**64 - 1]`, matching the backend unsigned 64-bit range. `min_gene_set_size`, `n_permutations`, and `n_jobs` are positive integers; `max_gene_set_size` is an integer at least `min_gene_set_size`.

This is a thin wrapper over GSEApy, not a reimplementation or a claim of equivalence to clusterProfiler. Results and numerical behavior depend on the installed backend version.
