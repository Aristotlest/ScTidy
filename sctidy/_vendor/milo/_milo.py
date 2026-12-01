# Vendored from pertpy 1.4.0 (pertpy/tools/_milo.py, MIT); see NOTICE and
# SOURCE_MANIFEST.json. Trimmed to the neighbourhood differential-abundance
# closure; every change against upstream is listed in SOURCE_MANIFEST.json.
from __future__ import annotations

import contextlib
import io
import random
import re
import warnings
from importlib.util import find_spec
from typing import TYPE_CHECKING, Any, Literal, Optional

import numpy as np
import pandas as pd
from anndata import AnnData

from ._mudata import MuData
from ._types import CSBase, cast_dense, cast_frame, cast_matrix
from ._milo_glmm import fit_nb_glmm_nhoods, log_cpm, parse_random_effects, random_effect_matrices

if TYPE_CHECKING:
    from collections.abc import Collection, Sequence

    from numpy.typing import ArrayLike

from scipy.linalg import null_space, solve
from scipy.sparse import coo_matrix, csr_matrix, issparse, spmatrix
from scipy.stats import chi2, false_discovery_control, rankdata

# ScTidy: pertpy 1.4.0 requires scipy>=1.16, whose scipy.linalg.solve accepts
# stacks of matrices (used by _nb_irls). With an older scipy every matrix of the
# stack is solved separately with the same call; with scipy>=1.16 the upstream
# batched call is used unchanged.
from scipy import __version__ as _scipy_version

_SCIPY_BATCHED_SOLVE = tuple(int(part) for part in re.findall(r"\d+", _scipy_version)[:2]) >= (1, 16)


def _solve(a: np.ndarray, b: np.ndarray, **kwargs) -> np.ndarray:
    if _SCIPY_BATCHED_SOLVE or a.ndim == 2:
        return solve(a, b, **kwargs)
    out = np.empty(a.shape[:-1] + b.shape[-1:], dtype=np.result_type(a, b, np.float64))
    for i in range(a.shape[0]):
        out[i] = solve(a[i], b[i], **kwargs)
    return out


def _contrast_vector(columns: list[str], model_contrasts: str, reference_levels: Collection[str] = ()) -> np.ndarray:
    """Turn an R style contrast such as ``conditionB-conditionA`` into weights over formulaic design columns.

    Formulaic names a coefficient ``condition[T.B]`` where R names it ``conditionB``, so the columns are matched on their R spelling.
    A term naming a reference level in ``reference_levels`` has no coefficient under treatment coding and weighs zero.
    """
    r_names = {column.replace("[T.", "").replace("[", "").replace("]", ""): column for column in columns}
    weights = pd.Series(0.0, index=columns)
    for sign, term in re.findall(r"([+-]?)\s*([^+-]+)", model_contrasts):
        name = term.strip()
        if name in r_names:
            weights[r_names[name]] += -1.0 if sign == "-" else 1.0
        elif name not in reference_levels:
            raise ValueError(
                f"Contrast term {name!r} does not match any coefficient of the design. Available: {sorted(r_names)}."
            )
    return weights.to_numpy()


def _check_residual_df(design_matrix: ArrayLike, design: str) -> None:
    """Reject designs that leave no residual degrees of freedom.

    Dispersions are not estimable without replication, which makes the solvers either fail deep inside R or return meaningless results.
    """
    matrix = np.asarray(design_matrix, dtype=float)
    n_samples = matrix.shape[0]
    rank = int(np.linalg.matrix_rank(matrix)) if n_samples else 0
    if n_samples > rank:
        return
    raise ValueError(
        f"Design {design!r} estimates {rank} coefficients from {n_samples} samples, leaving no residual degrees of freedom "
        "to estimate the dispersion. Differential abundance testing needs replicate samples per condition -- "
        "`sample_col` must identify biological replicates rather than the conditions themselves."
    )


def _weighted_bh(pvalues: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Density-weighted Benjamini-Hochberg adjustment (Cydar/Milo style).

    NaN p-values are passed through; infinite weights are treated as zero.
    """
    pvalues = np.asarray(pvalues, dtype=float)
    weights = np.asarray(weights, dtype=float)
    weights = np.where(np.isinf(weights), 0.0, weights)
    out = np.full_like(pvalues, np.nan)
    keep = ~np.isnan(pvalues)
    if not keep.any():
        return out
    p = pvalues[keep]
    w = weights[keep]
    o = np.argsort(p)
    p_sorted = p[o]
    w_sorted = w[o]
    adj_rev = (w.sum() * p_sorted / np.cumsum(w_sorted))[::-1]
    adj = np.minimum.accumulate(adj_rev)[::-1]
    adj = np.minimum(adj, 1.0)
    final = np.empty_like(p)
    final[o] = adj
    out[keep] = final
    return out


def _tmm_factors(
    counts: np.ndarray, lib_size: np.ndarray, *, log_ratio_trim: float = 0.3, sum_trim: float = 0.05
) -> np.ndarray:
    """TMM normalisation factors of a features x samples count matrix, ported from ``calcNormFactors`` of edgeR."""
    counts = np.asarray(counts, dtype=float)
    counts = counts[(counts > 0).any(axis=1)]
    lib_size = np.asarray(lib_size, dtype=float)
    n_samples = counts.shape[1]
    if counts.shape[0] == 0 or n_samples == 1:
        return np.ones(n_samples)

    upper_quartiles = np.quantile(counts, 0.75, axis=0) / lib_size
    if np.median(upper_quartiles) < 1e-20:
        ref = int(np.argmax(np.sqrt(counts).sum(axis=0)))
    else:
        ref = int(np.argmin(np.abs(upper_quartiles - upper_quartiles.mean())))

    factors = np.ones(n_samples)
    for i in range(n_samples):
        with np.errstate(divide="ignore", invalid="ignore"):
            obs, reference = counts[:, i] / lib_size[i], counts[:, ref] / lib_size[ref]
            log_ratio = np.log2(obs / reference)
            abs_expr = (np.log2(obs) + np.log2(reference)) / 2
            variance = (lib_size[i] - counts[:, i]) / lib_size[i] / counts[:, i]
            variance += (lib_size[ref] - counts[:, ref]) / lib_size[ref] / counts[:, ref]
        finite = np.isfinite(log_ratio) & np.isfinite(abs_expr)
        log_ratio, abs_expr, variance = log_ratio[finite], abs_expr[finite], variance[finite]
        if log_ratio.size == 0 or np.max(np.abs(log_ratio)) < 1e-6:
            continue
        n = log_ratio.size
        lo_ratio, lo_expr = np.floor(n * log_ratio_trim) + 1, np.floor(n * sum_trim) + 1
        rank_ratio, rank_expr = rankdata(log_ratio), rankdata(abs_expr)
        keep = (rank_ratio >= lo_ratio) & (rank_ratio <= n + 1 - lo_ratio)
        keep &= (rank_expr >= lo_expr) & (rank_expr <= n + 1 - lo_expr)
        with np.errstate(invalid="ignore"):
            log_factor = np.sum(log_ratio[keep] / variance[keep]) / np.sum(1 / variance[keep])
        factors[i] = 2 ** np.nan_to_num(log_factor)
    return factors / np.exp(np.mean(np.log(factors)))


def _closest_to_median(X: np.ndarray, indptr: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """For every row of a CSR pattern, the column whose position in ``X`` is closest to the median position of all its columns.

    Distances are computed like ``sklearn.metrics.pairwise.euclidean_distances``, which rounds them to float32 for float32 input, so that ties resolve to the same column.
    """
    closest = np.empty(len(indptr) - 1, dtype=np.int64)
    sizes = np.diff(indptr)
    for size in np.unique(sizes):
        same_size = np.flatnonzero(sizes == size)
        for rows in np.array_split(same_size, -(-same_size.size // 1024)):
            neighbours = indices[indptr[rows, None] + np.arange(size)]
            X_nn = X[neighbours]
            median = np.median(X_nn, axis=1).astype(np.float64)
            X_nn = X_nn.astype(np.float64)
            distances = -2 * (X_nn @ median[..., None])[..., 0]
            distances += np.einsum("mkd,mkd->mk", X_nn, X_nn)
            distances += np.einsum("md,md->m", median, median)[:, None]
            distances = distances.astype(np.float32 if X.dtype == np.float32 else np.float64)
            closest[rows] = neighbours[np.arange(len(rows)), np.sqrt(np.maximum(distances, 0)).argmin(axis=1)]
    return closest


def _nb_irls(
    counts: np.ndarray,
    size_factors: np.ndarray,
    design: np.ndarray,
    dispersions: np.ndarray,
    *,
    min_mu: float = 1e-6,
    beta_tol: float = 1e-8,
    max_beta: float = 30,
    maxiter: int = 250,
) -> tuple[np.ndarray, np.ndarray]:
    """Coefficients and unthresholded means of the ``irls_solver`` fits of pydeseq2 to every row of ``counts``, iterated jointly.

    Rows on which the iterations diverge are refit by ``irls_solver`` itself, which hands them over to L-BFGS-B.
    """
    from pydeseq2.utils import irls_solver, nb_nll

    n_rows, n_coefs = counts.shape[0], design.shape[1]
    if np.linalg.matrix_rank(design) == n_coefs:
        q, r = np.linalg.qr(design)
        beta = solve(r, q.T @ np.log(counts / size_factors + 0.1).T).T
    else:
        beta = np.zeros((n_rows, n_coefs))
        beta[:, 0] = np.log(counts / size_factors).mean(axis=1)
    mu = np.maximum(size_factors * np.exp(beta @ design.T), min_mu)
    deviance = np.full(n_rows, 1000.0)
    ridge = np.diag(np.repeat(1e-6, n_coefs))
    active = np.arange(n_rows)
    diverged = np.zeros(n_rows, dtype=bool)
    for iteration in range(1, maxiter + 1):
        if active.size == 0:
            break
        y, m, dispersion = counts[active], mu[active], dispersions[active]
        weights = m / (1.0 + m * dispersion[:, None])
        z = np.log(m / size_factors) + (y - m) / m
        hessian = (design.T * weights[:, None, :]) @ design + ridge
        beta_hat = _solve(hessian, ((weights * z) @ design)[..., None], assume_a="pos")[..., 0]
        diverging = (np.abs(beta_hat) > max_beta).any(axis=1) | (iteration >= maxiter)
        diverged[active[diverging]] = True
        active, beta_hat, dispersion = active[~diverging], beta_hat[~diverging], dispersion[~diverging]
        beta[active] = beta_hat
        mu[active] = np.maximum(size_factors * np.exp(beta_hat @ design.T), min_mu)
        previous = deviance[active]
        deviance[active] = -2 * nb_nll(counts[active].T, mu[active].T, dispersion)
        active = active[np.abs(deviance[active] - previous) / (np.abs(deviance[active]) + 0.1) > beta_tol]
    mu = size_factors * np.exp(beta @ design.T)
    for row in np.flatnonzero(diverged):
        beta[row], mu[row], *_ = irls_solver(counts[row], size_factors, design, dispersions[row], min_mu=min_mu)
    return beta, mu


def _nb_lrt(
    counts: np.ndarray,
    lib_size: np.ndarray,
    design: np.ndarray,
    contrast: np.ndarray,
    dispersions: np.ndarray,
    *,
    prior_count: float = 0.125,
) -> tuple[np.ndarray, np.ndarray]:
    """Log2 fold change of ``contrast`` and its negative binomial likelihood ratio test p-value for every neighbourhood.

    Like the test of edgeR in R Milo and unlike a Wald test, a likelihood ratio test keeps its power in neighbourhoods that a group barely populates.
    The fits therefore drop the floor of 0.5 that pydeseq2 puts on fitted means, which would cap the fold change in exactly those neighbourhoods.
    As in edgeR, the fold change comes from a refit with ``prior_count`` added in proportion to the library sizes, which keeps it finite when a group has no cells.
    """
    from pydeseq2.utils import nb_nll

    reduced = design @ null_space(contrast[None, :])
    prior = prior_count * lib_size / lib_size.mean()
    _, mu_full = _nb_irls(counts, lib_size, design, dispersions)
    _, mu_reduced = _nb_irls(counts, lib_size, reduced, dispersions)
    statistic = 2 * (nb_nll(counts.T, mu_reduced.T, dispersions) - nb_nll(counts.T, mu_full.T, dispersions))
    shrunk, _ = _nb_irls(counts + prior, lib_size + 2 * prior, design, dispersions)
    return shrunk @ contrast / np.log(2), chi2.sf(np.maximum(statistic, 0), df=1)


class Milo:
    """Python implementation of Milo."""

    def make_nhoods(
        self,
        data: AnnData | MuData,
        *,
        neighbors_key: str | None = None,
        feature_key: str | None = "rna",
        prop: float = 0.1,
        seed: int = 0,
        copy: bool = False,
    ):
        """Randomly sample vertices on a KNN graph to define neighbourhoods of cells.

        The set of neighborhoods get refined by computing the median profile for the neighbourhood in reduced dimensional space
        and by selecting the nearest vertex to this position.
        Thus, multiple neighbourhoods may be collapsed to prevent over-sampling the graph space.

        Args:
            data: AnnData object with KNN graph defined in `obsp` or MuData object with a modality with KNN graph defined in `obsp`
            neighbors_key: The key in `adata.obsp` or `mdata[feature_key].obsp` to use as KNN graph.
               If not specified, `make_nhoods` looks at `.obsp['connectivities']` for connectivities.
               If specified, looks at `.obsp[neighbors_key + '_connectivities']` for connectivities.
            feature_key: If input data is MuData, specify key to cell-level AnnData object.
            prop: Fraction of cells to sample for neighbourhood index search.
            seed: Random seed for cell sampling.
            copy: Determines whether a copy of the `adata` is returned.

        Returns:
            If `copy=True`, returns the copy of `adata` with the result in `.obs`, `.obsm`, and `.uns`.
            Otherwise:

            nhoods: :class:`scipy.sparse.csr_matrix` in `adata.obsm['nhoods']`.
            A binary matrix of cell to neighbourhood assignments, in which every index cell belongs to its own neighbourhood.
            Neighbourhoods in the columns are ordered by the order of the index cell in adata.obs_names

            nhood_ixs_refined: pandas.Series in `adata.obs['nhood_ixs_refined']`.
            A boolean indicating whether a cell is an index for a neighbourhood

            nhood_kth_distance: pandas.Series in `adata.obs['nhood_kth_distance']`.
            The distance to the kth nearest neighbour for each index cell (used for SpatialFDR correction)

            nhood_neighbors_key: `adata.uns["nhood_neighbors_key"]`
            KNN graph key, used for neighbourhood construction

        Examples:
            >>> import pertpy as pt
            >>> import scanpy as sc
            >>> adata = pt.ds.bhattacherjee()
            >>> milo = pt.tl.Milo()
            >>> mdata = milo.load(adata)
            >>> sc.pp.neighbors(mdata["rna"])
            >>> milo.make_nhoods(mdata["rna"])

        """
        if isinstance(data, MuData):
            adata = data[feature_key]
        if isinstance(data, AnnData):
            adata = data
        if copy:
            adata = adata.copy()

        # Get reduced dim used for KNN graph
        if neighbors_key is None:
            try:
                use_rep = adata.uns["neighbors"]["params"]["use_rep"]
            except KeyError:
                warnings.warn("Using X_pca as default embedding")
                use_rep = "X_pca"
            try:
                knn_graph = adata.obsp["connectivities"].copy()  # type: ignore[union-attr]
            except KeyError:
                warnings.warn('No "connectivities" slot in adata.obsp -- please run scanpy.pp.neighbors(adata) first')
                raise
        else:
            try:
                use_rep = adata.uns[neighbors_key]["params"]["use_rep"]
            except KeyError:
                warnings.warn("Using X_pca as default embedding")
                use_rep = "X_pca"
            knn_graph = adata.obsp[neighbors_key + "_connectivities"].copy()  # type: ignore[union-attr]

        X_dimred = cast_dense(adata.obsm[use_rep])
        n_ixs = int(np.round(adata.n_obs * prop))
        knn_graph[knn_graph != 0] = 1
        # ScTidy: a local generator replaces random.seed(seed) on the global
        # one; random.Random(seed).sample draws the identical vertices.
        random_vertices = random.Random(seed).sample(range(adata.n_obs), k=n_ixs)
        random_vertices.sort()
        ixs_nn = knn_graph[random_vertices, :]
        non_zero_rows, non_zero_cols = ixs_nn.nonzero()
        # nonzero() returns row indices sorted, so each vertex's neighbours are a contiguous slice
        row_bounds = np.searchsorted(non_zero_rows, np.arange(len(random_vertices) + 1))
        refined_vertices = _closest_to_median(X_dimred, row_bounds, non_zero_cols)

        refined_vertices = np.unique(refined_vertices)
        refined_vertices.sort()

        knn_graph.setdiag(1)  # type: ignore[union-attr]
        nhoods = knn_graph[:, refined_vertices]
        adata.obsm["nhoods"] = nhoods

        # Add ixs to adata
        adata.obs["nhood_ixs_random"] = adata.obs_names.isin(adata.obs_names[random_vertices])
        adata.obs["nhood_ixs_refined"] = adata.obs_names.isin(adata.obs_names[refined_vertices])
        adata.obs["nhood_ixs_refined"] = adata.obs["nhood_ixs_refined"].astype("int")  # type: ignore[assignment]
        adata.obs["nhood_ixs_random"] = adata.obs["nhood_ixs_random"].astype("int")  # type: ignore[assignment]
        adata.uns["nhood_neighbors_key"] = neighbors_key
        # Store distance to K-th nearest neighbor (used for spatial FDR correction)
        knn_dists = adata.obsp["distances"] if neighbors_key is None else adata.obsp[neighbors_key + "_distances"]

        nhood_ixs = adata.obs["nhood_ixs_refined"] == 1
        dist_mat = knn_dists[np.asarray(nhood_ixs), :]
        k_distances = dist_mat.max(1).toarray().ravel()  # type: ignore[arg-type, union-attr]
        adata.obs["nhood_kth_distance"] = 0
        adata.obs["nhood_kth_distance"] = adata.obs["nhood_kth_distance"].astype(float)  # type: ignore[assignment]
        adata.obs.loc[adata.obs["nhood_ixs_refined"] == 1, "nhood_kth_distance"] = k_distances  # type: ignore[union-attr]

        if copy:
            return adata

    def count_nhoods(
        self,
        data: AnnData | MuData,
        sample_col: str,
        feature_key: str | None = "rna",
    ):
        """Builds a sample-level AnnData object storing the matrix of cell counts per sample per neighbourhood.

        Args:
            data: AnnData object with neighbourhoods defined in `obsm['nhoods']` or MuData object with a modality with neighbourhoods defined in `obsm['nhoods']`
            sample_col: Column in adata.obs that contains sample information
            feature_key: If input data is MuData, specify key to cell-level AnnData object.

        Returns:
            MuData object storing the original (i.e. rna) AnnData in `mudata[feature_key]`
            and the compositional anndata storing the neighbourhood cell counts in `mudata['milo']`.
            Here:
            - `mudata['milo'].obs_names` are samples (defined from `adata.obs['sample_col']`)
            - `mudata['milo'].var_names` are neighbourhoods
            - `mudata['milo'].X` is the matrix counting the number of cells from each
            sample in each neighbourhood

        Examples:
            >>> import pertpy as pt
            >>> import scanpy as sc
            >>> adata = pt.ds.bhattacherjee()
            >>> milo = pt.tl.Milo()
            >>> mdata = milo.load(adata)
            >>> sc.pp.neighbors(mdata["rna"])
            >>> milo.make_nhoods(mdata["rna"])
            >>> mdata = milo.count_nhoods(mdata, sample_col="orig.ident")

        """
        if isinstance(data, MuData):
            adata = data[feature_key]
        if isinstance(data, AnnData):
            adata = data
        if isinstance(adata, AnnData):
            try:
                nhoods = adata.obsm["nhoods"]
            except KeyError:
                warnings.warn('Cannot find "nhoods" slot in adata.obsm -- please run milopy.make_nhoods(adata)')
                raise
        # Make nhood abundance matrix
        sample_dummies = pd.get_dummies(adata.obs[sample_col])  # type: ignore[arg-type]
        all_samples = sample_dummies.columns
        nhood_count_mat = csr_matrix(nhoods).T.dot(csr_matrix(sample_dummies.values))  # type: ignore[arg-type]
        sample_obs = pd.DataFrame(index=all_samples)
        sample_adata = AnnData(X=nhood_count_mat.T, obs=sample_obs)
        sample_adata.uns["sample_col"] = sample_col
        # Save nhood index info
        obs = adata.obs
        sample_adata.var["index_cell"] = adata.obs_names[obs["nhood_ixs_refined"] == 1]  # type: ignore[index]
        sample_adata.var["kth_distance"] = obs.loc[obs["nhood_ixs_refined"] == 1, "nhood_kth_distance"].values  # type: ignore[index, union-attr]

        if isinstance(data, MuData):
            data.mod["milo"] = sample_adata  # type: ignore[index]
            return data
        else:
            milo_mdata = MuData({feature_key: adata, "milo": sample_adata})  # type: ignore[dict-item]
            return milo_mdata

    def da_nhoods(
        self,
        mdata: MuData,
        *,
        design: str,
        model_contrasts: str | None = None,
        subset_samples: list[str] | None = None,
        add_intercept: bool = True,
        feature_key: str | None = "rna",
        reml: bool = True,
        max_iter: int = 50,
        tol: float = 1e-5,
        solver: Literal["edger", "pydeseq2"] = "pydeseq2",
    ):
        """Performs differential abundance testing on neighbourhoods using QLF test implementation as implemented in edgeR.

        A random intercept in the design switches to a negative binomial mixed model, which accounts for repeated measurements of the same donor, batch or timepoint instead of treating every sample as independent.

        The design must leave residual degrees of freedom, so there have to be more samples than coefficients.
        Testing one sample per condition raises a `ValueError` because the dispersion is then not estimable.

        Args:
            mdata: MuData object
            design: Formula for the test, following glm syntax from R (e.g. '~ condition').
                    Terms should be columns in `milo_mdata[feature_key].obs`.
                    Random intercepts follow the `(1 | variable)` syntax of R Milo (e.g. '~ condition + (1 | donor)') and fit a mixed model.
            model_contrasts: A string vector that defines the contrasts used to perform DA testing, following glm syntax from R (e.g. "conditionDisease - conditionControl").
                             If no contrast is specified (default), then the last categorical level in condition of interest is used as the test group.
            subset_samples: subset of samples (obs in `milo_mdata['milo']`) to use for the test.
            add_intercept: whether to include an intercept in the model. If False, this is equivalent to adding + 0 in the design formula.
                When model_contrasts is specified, this is set to False by default.
            feature_key: If input data is MuData, specify key to cell-level AnnData object.
            reml: Whether a mixed model estimates its variance components by restricted maximum likelihood rather than maximum likelihood.
            max_iter: Maximum number of iterations of a mixed model fit.
            tol: Convergence tolerance of a mixed model fit.
            solver: The solver to fit the model to, ignored for a mixed model.
                The "edger" solver reproduces the R implementation (edgeR quasi-likelihood F-test, legacy=TRUE)
                with the pure-Python port of edgeR 5.0.0 vendored by ScTidy; it needs formulaic but not R.
                The "pydeseq2" solver requires pydeseq2 but not R.
                It normalises like R Milo, estimates the dispersions with pydeseq2 and tests with a likelihood ratio test, which comes close to the quasi-likelihood F-test of edgeR without reproducing it exactly.

        Returns:
            None, modifies `milo_mdata['milo']` in place, adding the results of the DA test to `.var`:
            - `logFC` stores the log fold change in cell abundance (coefficient from the GLM)
            - `PValue` stores the p-value for the QLF test before multiple testing correction
            - `SpatialFDR` stores the p-value adjusted for multiple testing to limit the false discovery rate,
                calculated with weighted Benjamini-Hochberg procedure

            For a mixed model, `SE`, `tvalue`, one `<variable>_variance` per random intercept, `Dispersion`,
            `Logliklihood` and `Converged` are added as well.

        Examples:
            >>> import pertpy as pt
            >>> import scanpy as sc
            >>> adata = pt.ds.bhattacherjee()
            >>> milo = pt.tl.Milo()
            >>> mdata = milo.load(adata)
            >>> sc.pp.neighbors(mdata["rna"])
            >>> milo.make_nhoods(mdata["rna"])
            >>> mdata = milo.count_nhoods(mdata, sample_col="orig.ident")
            >>> milo.da_nhoods(mdata, design="~label")
        """
        try:
            sample_adata = mdata["milo"]
        except KeyError:
            warnings.warn(
                "milo_mdata should be a MuData object with two slots:"
                " feature_key and 'milo' - please run milopy.count_nhoods() first"
            )
            raise
        adata = mdata[feature_key]

        fixed_design, random_effects = parse_random_effects(design)
        covariates = [x.strip(" ") for x in set(re.split("\\+|\\*", fixed_design.lstrip("~ ")))]
        covariates = [x for x in covariates if x not in {"", "0", "1"}] + random_effects

        # Add covariates used for testing to sample_adata.var
        sample_col = sample_adata.uns["sample_col"]
        try:
            sample_obs = adata.obs[covariates + [sample_col]].drop_duplicates()  # type: ignore[union-attr]
        except KeyError:
            missing_cov = [x for x in covariates if x not in sample_adata.obs.columns]
            warnings.warn("Covariates {c} are not columns in adata.obs".format(c=" ".join(missing_cov)))
            raise
        sample_obs = sample_obs[covariates + [sample_col]]
        sample_obs.index = sample_obs[sample_col].astype("str")

        try:
            assert sample_obs.loc[sample_adata.obs_names].shape[0] == len(sample_adata.obs_names)
        except AssertionError:
            warnings.warn(
                f"Values in mdata[{feature_key}].obs[{covariates}] cannot be unambiguously assigned to each sample"
                f" -- each sample value should match a single covariate value"
            )
            raise
        sample_adata.obs = sample_obs.loc[sample_adata.obs_names]

        # Get design dataframe
        try:
            design_df = sample_adata.obs[covariates]
        except KeyError:
            missing_cov = [x for x in covariates if x not in sample_adata.obs.columns]
            warnings.warn(
                'Covariates {c} are not columns in adata.uns["sample_adata"].obs'.format(c=" ".join(missing_cov))
            )
            raise
        # Get count matrix
        count_mat = sample_adata.X.T.toarray()  # type: ignore[union-attr]
        lib_size = count_mat.sum(0)

        # Filter out samples with zero counts
        keep_smp = lib_size > 0

        # Subset samples
        if subset_samples is not None:
            keep_smp = keep_smp & sample_adata.obs_names.isin(subset_samples)

        # Filter out nhoods with zero counts (they can appear after sample filtering)
        keep_nhoods = count_mat[:, keep_smp].sum(1) > 0

        design_df = design_df[keep_smp].copy()
        for column in design_df.columns:
            if isinstance(design_df[column].dtype, pd.CategoricalDtype):
                design_df[column] = design_df[column].cat.remove_unused_categories()

        fixed = fixed_design if add_intercept and model_contrasts is None else fixed_design + " + 0"
        reference_levels = {
            f"{column}{design_df[column].astype('category').cat.categories[0]}"
            for column in design_df.select_dtypes(exclude="number").columns
        }
        if random_effects:
            # ScTidy: formulaic_contrasts.FormulaicContrasts(design_df, fixed).design_matrix
            # materialises the formula with a PandasMaterializer subclass that only
            # records factor metadata; the plain formulaic PandasMaterializer builds
            # the identical matrix without the formulaic-contrasts dependency.
            if find_spec("formulaic") is None:
                raise ImportError(
                    "formulaic is required for mixed models. Install with: pip install 'sctidy[de]'"
                )
            from formulaic.materializers import PandasMaterializer

            design_matrix = PandasMaterializer(design_df).get_model_matrix(fixed)
            _check_residual_df(design_matrix, design)
            counts_filtered = count_mat[np.ix_(keep_nhoods, keep_smp)]
            lib_size_filtered = lib_size[keep_smp]

            res = fit_nb_glmm_nhoods(
                counts_filtered,
                np.asarray(design_matrix, dtype=float),
                random_effect_matrices(design_df, random_effects),
                np.log(lib_size_filtered),
                contrast=_contrast_vector(list(design_matrix.columns), model_contrasts, reference_levels)
                if model_contrasts is not None
                else None,
                reml=reml,
                max_iter=max_iter,
                tol=tol,
            )
            fitted = res["logFC"].notna()
            if separated := int((~fitted).sum()):
                warnings.warn(
                    f"{separated} out of {len(res)} neighbourhoods have a group without any cells, so their fold change "
                    "is not identifiable and is reported as NaN."
                )
            if not_converged := int((~res["Converged"] & fitted).sum()):
                warnings.warn(
                    f"{not_converged} out of {int(fitted.sum())} fitted neighbourhoods did not converge; "
                    "consider increasing `max_iter`."
                )
        elif solver == "edger":
            # ScTidy: upstream drives R edgeR/limma through rpy2. Here the same calls run on the
            # pure-Python port of edgeR 5.0.0 in sctidy._vendor.edger (estimateDisp,
            # glmQLFit(legacy=TRUE), glmQLFTest), the R model.matrix is built by formulaic,
            # calcNormFactors(method="TMM") is _tmm_factors and limma makeContrasts is
            # _contrast_vector without reference levels (an unknown term raises, as in R).
            if find_spec("formulaic") is None:
                raise ImportError("formulaic is required for solver='edger'. Install with: pip install 'sctidy[de]'")
            from formulaic.materializers import PandasMaterializer

            from ..edger import estimate_disp, glm_ql_fit_legacy, glm_ql_ftest

            # Define model matrix
            design_df = design_df.astype(dict.fromkeys(design_df.select_dtypes(exclude=["number"]).columns, "category"))
            model = PandasMaterializer(design_df).get_model_matrix(fixed)
            model_np = np.asarray(model, dtype=float)
            _check_residual_df(model_np, design)

            # Fit NB-GLM
            counts_filtered = count_mat[np.ix_(keep_nhoods, keep_smp)].astype(float)
            lib_size_filtered = lib_size[keep_smp].astype(float)
            norm_factors = _tmm_factors(counts_filtered, lib_size_filtered)
            dge = estimate_disp(counts_filtered, model_np, lib_size=lib_size_filtered, norm_factors=norm_factors)
            fit = glm_ql_fit_legacy(
                counts_filtered,
                model_np,
                dispersion=dge["trended_dispersion"],
                lib_size=lib_size_filtered,
                norm_factors=norm_factors,
                ave_log_cpm_values=dge["ave_log_cpm"],
                robust=True,
            )
            # Test
            n_coef = model_np.shape[1]
            if model_contrasts is not None:
                try:
                    mod_contrast = _contrast_vector(list(model.columns), model_contrasts)
                except ValueError as err:
                    r_columns = [c.replace("[T.", "").replace("[", "").replace("]", "") for c in model.columns]
                    warnings.warn(
                        f"Failed to build contrast {model_contrasts!r} against model columns {r_columns}. "
                        "The reference level is dropped from the design matrix when an intercept is fit, so it cannot appear in a contrast — "
                        "either pick another level pair or pass `add_intercept=False`."
                    )
                    raise ValueError(
                        f"Failed to build contrast {model_contrasts!r} against model columns {r_columns}."
                    ) from err
                res = glm_ql_ftest(fit, contrast=mod_contrast)["table"]
            else:
                res = glm_ql_ftest(fit, coef=n_coef - 1)["table"]
            # topTags(sort.by="none", n=Inf): the table plus Benjamini-Hochberg FDR
            res = res.assign(FDR=false_discovery_control(res["PValue"].to_numpy(dtype=float)))
        elif solver == "pydeseq2":
            if find_spec("pydeseq2") is None:
                raise ImportError("pydeseq2 is required but not installed. Install with: pip install 'sctidy[de]'")

            from pydeseq2.dds import DeseqDataSet

            counts_filtered = count_mat[np.ix_(keep_nhoods, keep_smp)]
            lib_size_filtered = lib_size[keep_smp]
            design_df_filtered = design_df.copy()

            design_df_filtered = design_df_filtered.astype(
                dict.fromkeys(design_df_filtered.select_dtypes(exclude=["number"]).columns, "category")
            )

            dds = DeseqDataSet(
                counts=pd.DataFrame(counts_filtered.T, index=design_df_filtered.index),
                metadata=design_df_filtered,
                design=fixed if fixed.startswith("~") else f"~{fixed}",
                # ScTidy: one worker (upstream default n_cpus=None uses every core) and no progress
                # printing; dispersions are fitted per neighbourhood, so the values do not change.
                n_cpus=1,
                quiet=True,
            )

            design_matrix = cast_frame(dds.obsm["design_matrix"])
            _check_residual_df(design_matrix, design)

            effective_lib_size = lib_size_filtered * _tmm_factors(counts_filtered, lib_size_filtered)
            size_factors = effective_lib_size / np.exp(np.mean(np.log(effective_lib_size)))
            normed_counts = counts_filtered.T / size_factors[:, None]
            dds.obs["size_factors"] = size_factors
            dds.layers["normed_counts"] = normed_counts
            dds.var["_normed_means"] = normed_counts.mean(axis=0)
            dds.fit_genewise_dispersions()
            dds.fit_dispersion_trend()
            dds.fit_dispersion_prior()
            dds.fit_MAP_dispersions()

            contrast = (
                _contrast_vector(list(design_matrix.columns), model_contrasts, reference_levels)
                if model_contrasts is not None
                else np.eye(design_matrix.shape[1])[-1]
            )
            logfc, pvalues = _nb_lrt(
                counts_filtered,
                effective_lib_size,
                design_matrix.to_numpy(dtype=float),
                contrast,
                cast_frame(dds.var)["dispersions"].to_numpy(),
            )
            res = pd.DataFrame(
                {
                    "logFC": logfc,
                    "logCPM": log_cpm(counts_filtered),
                    "PValue": pvalues,
                    "FDR": false_discovery_control(pvalues),
                }
            )
        else:
            # ScTidy: upstream fails later with an UnboundLocalError on `res`.
            raise ValueError(f"solver must be 'edger' or 'pydeseq2', got {solver!r}")

        res.index = sample_adata.var_names[keep_nhoods]
        written = [*res.columns, "SpatialFDR"]
        stale = [
            col
            for col in dict.fromkeys([*sample_adata.uns.get("da_nhoods_columns", []), *written])
            if col in sample_adata.var.columns
        ]
        if stale:
            sample_adata.var = sample_adata.var.drop(columns=stale)  # type: ignore[union-attr]
        sample_adata.var = pd.concat([sample_adata.var, res], axis=1)  # type: ignore[call-overload]
        sample_adata.uns["da_nhoods_columns"] = written

        self._graph_spatial_fdr(sample_adata)  # type: ignore[arg-type]

    def annotate_nhoods(
        self,
        mdata: MuData,
        anno_col: str,
        feature_key: str | None = "rna",
    ):
        """Assigns a categorical label to neighbourhoods, based on the most frequent label among cells in each neighbourhood. This can be useful to stratify DA testing results by cell types or samples.

        Args:
            mdata: MuData object
            anno_col: Column in adata.obs containing the cell annotations to use for nhood labelling
            feature_key: If input data is MuData, specify key to cell-level AnnData object.

        Returns:
            Adds in place.
            - `milo_mdata['milo'].var["nhood_annotation"]`: assigning a label to each nhood
            - `milo_mdata['milo'].var["nhood_annotation_frac"]` stores the fraciton of cells in the neighbourhood with the assigned label
            - `milo_mdata['milo'].varm['frac_annotation']`: stores the fraction of cells from each label in each nhood
            - `milo_mdata['milo'].uns["annotation_labels"]`: stores the column names for `milo_mdata['milo'].varm['frac_annotation']`

        Examples:
            >>> import pertpy as pt
            >>> import scanpy as sc
            >>> adata = pt.ds.bhattacherjee()
            >>> milo = pt.tl.Milo()
            >>> mdata = milo.load(adata)
            >>> sc.pp.neighbors(mdata["rna"])
            >>> milo.make_nhoods(mdata["rna"])
            >>> mdata = milo.count_nhoods(mdata, sample_col="orig.ident")
            >>> milo.annotate_nhoods(mdata, anno_col="cell_type")

        """
        try:
            sample_adata = mdata["milo"]
        except KeyError:
            warnings.warn(
                "milo_mdata should be a MuData object with two slots: feature_key and 'milo' - please run milopy.count_nhoods(adata) first"
            )
            raise
        adata = mdata[feature_key]

        # Check value is not numeric
        if pd.api.types.is_numeric_dtype(adata.obs[anno_col]):
            raise ValueError(
                "adata.obs[anno_col] is not of categorical type - please use milopy.utils.annotate_nhoods_continuous for continuous variables"
            )

        anno_dummies = pd.get_dummies(adata.obs[anno_col])  # type: ignore[arg-type]
        anno_count = adata.obsm["nhoods"].T.dot(csr_matrix(anno_dummies.values))  # type: ignore[call-overload, type-var, union-attr]
        anno_count_dense = anno_count.toarray()
        anno_sum = anno_count_dense.sum(1)
        anno_frac = np.divide(anno_count_dense, anno_sum[:, np.newaxis])

        anno_frac_dataframe = pd.DataFrame(anno_frac, columns=anno_dummies.columns, index=sample_adata.var_names)
        sample_adata.varm["frac_annotation"] = anno_frac_dataframe.values
        sample_adata.uns["annotation_labels"] = anno_frac_dataframe.columns.to_list()
        sample_adata.uns["annotation_obs"] = anno_col
        sample_adata.var["nhood_annotation"] = anno_frac_dataframe.idxmax(axis=1)
        sample_adata.var["nhood_annotation_frac"] = anno_frac_dataframe.max(axis=1)

    def annotate_nhoods_continuous(self, mdata: MuData, anno_col: str, feature_key: str | None = "rna"):
        """Assigns a continuous value to neighbourhoods, based on mean cell level covariate stored in adata.obs.

        This can be useful to correlate DA log-foldChanges with continuous covariates such as pseudotime, gene expression scores etc...

        Args:
            mdata: MuData object
            anno_col: Column in adata.obs containing the cell annotations to use for nhood labelling
            feature_key: If input data is MuData, specify key to cell-level AnnData object.

        Returns:
            Adds in place.
            - `milo_mdata['milo'].var["nhood_{anno_col}"]`: assigning a continuous value to each nhood

        Examples:
            >>> import pertpy as pt
            >>> import scanpy as sc
            >>> adata = pt.ds.bhattacherjee()
            >>> milo = pt.tl.Milo()
            >>> mdata = milo.load(adata)
            >>> sc.pp.neighbors(mdata["rna"])
            >>> milo.make_nhoods(mdata["rna"])
            >>> mdata = milo.count_nhoods(mdata, sample_col="orig.ident")
            >>> milo.annotate_nhoods_continuous(mdata, anno_col="nUMI")
        """
        if "milo" not in mdata.mod:
            raise ValueError(
                "milo_mdata should be a MuData object with two slots: feature_key and 'milo' - please run milopy.count_nhoods(adata) first"
            )
        adata = mdata[feature_key]

        # Check value is not categorical
        if not pd.api.types.is_numeric_dtype(adata.obs[anno_col]):
            raise ValueError(
                "adata.obs[anno_col] is not of continuous type - please use milopy.utils.annotate_nhoods for categorical variables"
            )

        anno_val = adata.obsm["nhoods"].T.dot(csr_matrix(adata.obs[anno_col]).T)  # type: ignore[call-overload, type-var, union-attr]

        mean_anno_val = anno_val.toarray() / np.array(adata.obsm["nhoods"].T.sum(1))  # type: ignore[arg-type, call-arg, union-attr]

        mdata["milo"].var[f"nhood_{anno_col}"] = mean_anno_val

    def _graph_spatial_fdr(
        self,
        sample_adata: AnnData,
    ):
        """FDR correction weighted on inverse of connectivity of neighbourhoods.

        The distance to the k-th nearest neighbor is used as a measure of connectivity.

        Args:
            sample_adata: Sample-level AnnData.
        """
        weights = 1.0 / np.asarray(sample_adata.var["kth_distance"], dtype=float)
        adjp = _weighted_bh(cast_frame(sample_adata.var)["PValue"].to_numpy(dtype=float), weights)
        sample_adata.var["SpatialFDR"] = adjp
        # Fill missing values with 1 to avoid downstream NaN complications
        # e.g. https://github.com/scverse/pertpy/issues/912
        sample_adata.var["SpatialFDR"] = cast_frame(sample_adata.var)["SpatialFDR"].fillna(1)
