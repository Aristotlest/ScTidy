"""Natural-cubic-spline fixed-size NB tests, independently implemented mathematics.

Reference: VGAM 1.1.14 sm.ns and Monocle2 diff_test_helper (Artistic-2.0).
No penalized GAM, generic formula parser, dispersion estimation, or BEAM.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.interpolate import BSpline
from scipy.linalg import qr
from scipy.special import gammaln, expit
from scipy.stats import chi2

from sctidy.trajectory.monocle2_preprocessing import _ids, _integer, _flag
from sctidy.trajectory.monocle2_differential import _groups
from sctidy._r.stats import p_adjust_bh
from sctidy.core._threads import single_threaded
from sctidy.core._boundary import sctidy_io

__all__ = ['NaturalSplineBasis', 'fit_monocle2_fixed_size_nb_glm',
           'fit_monocle2_gene_trends', 'compare_monocle2_smooth_groups',
           'run_monocle2_design_test']


def _real_vector(value, name):
    a = np.asarray(value)
    if a.ndim != 1 or a.dtype.kind not in 'iuf' or not np.isfinite(a).all():
        raise ValueError(f'{name} must be a finite real nonboolean vector')
    return a.astype(float, copy=True)


class NaturalSplineBasis:
    """VGAM sm.ns(x, df=df, intercept=FALSE) basis on a frozen training range.

    Interior knots are type-7 quantiles; cubic B-splines satisfy zero boundary
    second derivatives. The first B-spline is removed, then a complete QR of
    the two constraints supplies the natural null space (VGAM coordinates).
    Public prediction rejects extrapolation rather than silently extending.
    Repeated interior knots / knots touching boundaries are not supported.

    Parameters
    ----------
    x : required
        Finite real 1-D training values (e.g. pseudotime).
    df : default 3
        Degrees of freedom (integer >= 1); sets ``df - 1`` interior knots and the number of basis
        columns.

    Returns
    -------
    a ``NaturalSplineBasis`` instance.

    Examples
    --------
    >>> from sctidy.trajectory.monocle2_smooth import NaturalSplineBasis
    >>> basis = NaturalSplineBasis(pseudotime, df=3)
    """

    def __init__(self, x, df=3):
        self.df = _integer(df, 'df', 1)
        x = _real_vector(x, 'pseudotime')
        if len(x) < self.df+1 or len(np.unique(x)) < self.df+1:
            raise ValueError('insufficient_distinct_pseudotimes')
        self.boundary = np.array([x.min(), x.max()])
        self.knots = np.quantile(x, np.arange(1, self.df)/self.df)
        if (self.boundary[0] == self.boundary[1] or
                np.any(np.diff(np.r_[self.boundary[0], self.knots, self.boundary[1]]) <= 0)):
            raise ValueError('degenerate_spline_knots')
        self.augmented_knots = np.r_[np.repeat(self.boundary[0], 4), self.knots,
                                    np.repeat(self.boundary[1], 4)]
        n = len(self.augmented_knots)-4
        self._bs = BSpline(self.augmented_knots, np.eye(n), 3, extrapolate=False)
        constraints = self._bs(self.boundary, nu=2)[:, 1:]
        self.transform_matrix = qr(constraints.T, mode='full')[0][:, 2:]

    def transform(self, x):
        """Evaluates the frozen basis at new values; values outside the training range raise.

        Parameters
        ----------
        x : required
            Finite real 1-D values inside the training range.

        Returns
        -------
        basis matrix (``len(x)`` x ``df``) as a float ndarray.

        Examples
        --------
        >>> from sctidy.trajectory.monocle2_smooth import NaturalSplineBasis
        >>> basis = NaturalSplineBasis(pseudotime, df=3)
        >>> basis_matrix = basis.transform(pseudotime_grid)
        """
        x = _real_vector(x, 'prediction pseudotime')
        if np.any(x < self.boundary[0]) or np.any(x > self.boundary[1]):
            raise ValueError('predictions must stay inside the training range')
        return self._bs(x)[:, 1:] @ self.transform_matrix

    def parameters(self):
        """The frozen basis parameters.

        Returns
        -------
        dict with ``df``, ``knots``, ``boundary`` and the QR ``transform`` matrix.

        Examples
        --------
        >>> from sctidy.trajectory.monocle2_smooth import NaturalSplineBasis
        >>> basis = NaturalSplineBasis(pseudotime, df=3)
        >>> basis_parameters = basis.parameters()
        """
        return dict(df=self.df, knots=self.knots.copy(), boundary=self.boundary.copy(),
                    transform=self.transform_matrix.copy())


def _loglik_score_info(beta, X, y, size):
    """Full log likelihood, score and observed information, log-link, fixed size."""
    eta = X @ beta
    with np.errstate(over='ignore', invalid='ignore', under='ignore'):
        if np.isinf(size):
            mu = np.exp(eta)
            ll = np.sum(y*eta-mu-gammaln(y+1))
            residual, weight = y-mu, mu
        else:
            logsize = np.log(size)
            z = eta-logsize
            logden = np.logaddexp(0., z)
            # log(mu/(r+mu)) and log(r/(r+mu)), without rounded probabilities.
            ll = np.sum(gammaln(y+size)-gammaln(size)-gammaln(y+1)
                        - y*np.logaddexp(0., -z) - size*logden)
            p = expit(z)
            residual = y*expit(-z)-size*p
            weight = (y+size)*p*expit(-z)
        return float(ll), X.T @ residual, X.T @ (weight[:, None]*X)


@sctidy_io
@single_threaded
def fit_monocle2_fixed_size_nb_glm(design, response, size, *, max_iter=100, tol=1e-9):
    """Fit an unpenalized log-link NB GLM at a single fixed positive size.

    size=Inf explicitly requests the Poisson limit. No bounds, clipping, size
    estimation or regularization. Full-rank design with residual degrees of
    freedom required. All-zero responses have a boundary supremum, not finite
    coefficients; return failure rather than asserting finite MLE convergence.
    Diagnostics distinguish line-search / information / iteration failures.

    Parameters
    ----------
    design : required
        Finite real design matrix (cells x columns), aligned with ``response``.
    response : required
        Non-negative integer response vector.
    size : required
        Positive NB size; ``numpy.inf`` explicitly requests the Poisson limit.
    max_iter : default 100
        Maximum Newton iterations (integer >= 1).
    tol : default 1e-09
        Positive tolerance for the score norm (scaled by ``1 + mean(y)``); the linear-scale Newton
        step must also be below ``sqrt(tol)``.

    Returns
    -------
    dict with ``converged``, ``reason``, ``rank``, ``iterations``, ``coefficients``, ``fitted``,
    ``loglik`` and ``score_norm``.

    Examples
    --------
    >>> from sctidy.trajectory.monocle2_smooth import fit_monocle2_fixed_size_nb_glm
    >>> glm_fit = fit_monocle2_fixed_size_nb_glm(design_matrix, gene_counts, 2.5)
    """
    X = np.asarray(design)
    y = _real_vector(response, 'response')
    if (X.ndim != 2 or X.dtype.kind not in 'iuf' or X.shape[0] != len(y)
            or not np.isfinite(X).all() or X.shape[1] == 0):
        raise ValueError('design must be a finite real matrix aligned with response')
    X = X.astype(float, copy=True)
    if np.any(y < 0) or np.any(y != np.rint(y)):
        raise ValueError('response must contain nonnegative integers')
    if (isinstance(size, (bool, np.bool_)) or np.ndim(size) != 0 or
            not np.isrealobj(size) or np.isnan(size) or size <= 0):
        raise ValueError('size must be positive finite or positive infinity')
    size = float(size)
    iterations = _integer(max_iter, 'max_iter', 1)
    if isinstance(tol, (bool, np.bool_)) or not np.isrealobj(tol) or not np.isscalar(tol) or not np.isfinite(tol) or tol <= 0:
        raise ValueError('tol must be finite positive')
    rank = int(np.linalg.matrix_rank(X))
    out = dict(converged=False, reason=None, rank=rank, iterations=0,
               coefficients=None, fitted=None, loglik=np.nan, score_norm=np.nan)
    if rank != X.shape[1]:
        out['reason'] = 'rank_deficient'
        return out
    if len(y) <= rank:
        out['reason'] = 'insufficient_cells'
        return out
    if not np.any(y):
        out['reason'] = 'all_zero_boundary'
        return out
    # Orthonormal coordinates avoid arbitrary spline-column scaling in Newton steps.
    Q, R = np.linalg.qr(X, mode='reduced')
    beta = np.linalg.lstsq(Q, np.full(len(y), np.log(y.mean())), rcond=None)[0]
    for iteration in range(iterations):
        ll, score, info = _loglik_score_info(beta, Q, y, size)
        norm = float(np.max(np.abs(score)))
        out.update(iterations=iteration+1, score_norm=norm)
        if not np.isfinite(ll) or not np.isfinite(info).all() or not np.isfinite(score).all():
            out['reason'] = 'nonfinite_likelihood'
            return out
        try:
            step = np.linalg.solve(info, score)
        except np.linalg.LinAlgError:
            out['reason'] = 'singular_information'
            return out
        # Score AND Newton step: a near-zero score alone can falsely accept a
        # log-link boundary with vanishing information and diverging coefficients.
        if norm <= tol*(1+float(y.mean())) and np.max(np.abs(Q @ step)) <= np.sqrt(tol):
            coefficients = np.linalg.solve(R, beta)
            with np.errstate(over='ignore', under='ignore'):
                fitted = np.exp(X @ coefficients)
            if not np.isfinite(fitted).all() or np.any(fitted == 0):
                out['reason'] = 'nonfinite_prediction'
                return out
            out.update(converged=True, coefficients=coefficients, fitted=fitted, loglik=ll)
            return out
        accepted = False
        for halve in range(40):
            candidate = beta + step * (0.5**halve)
            trial = _loglik_score_info(candidate, Q, y, size)[0]
            if np.isfinite(trial) and trial >= ll-1e-12*(1+abs(ll)):
                beta, accepted = candidate, True
                break
        if not accepted:
            out['reason'] = 'line_search_failed'
            return out
    out['reason'] = 'max_iter_reached'
    return out


def _inputs(counts, metadata, size_factors, dispersion_function, gene_ids, cell_ids,
            pseudotime_column, relative_expression, count_mode):
    relative = _flag(relative_expression, 'relative_expression')
    if count_mode not in ('integer', 'rounded_reference'):
        raise ValueError('count_mode must be integer or rounded_reference')
    if not callable(dispersion_function):
        raise ValueError('dispersion_function must be callable')
    if isinstance(counts, pd.DataFrame):
        if gene_ids is not None or cell_ids is not None:
            raise ValueError('DataFrame already supplies IDs')
        genes, cells = _ids(counts.index, 'gene IDs'), _ids(counts.columns, 'cell IDs')
        raw = counts.to_numpy(copy=True)
    elif sparse.issparse(counts):
        genes, cells = _ids(gene_ids, 'gene_ids'), _ids(cell_ids, 'cell_ids')
        raw = counts.copy()
    else:
        raise ValueError('counts must be a DataFrame or sparse matrix with IDs')
    if raw.shape != (len(genes), len(cells)) or not len(genes) or len(cells) < 2:
        raise ValueError('counts shape/IDs disagree or fewer than two cells')
    values = raw.tocoo(copy=False).data if sparse.issparse(raw) else raw
    if values.dtype.kind not in 'iuf' or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError('counts must be finite nonnegative real nonboolean numbers')
    if sparse.issparse(raw):
        raw = raw.astype(float).tocsr(copy=True)
        raw.sum_duplicates()
        values = raw.data
        if not np.isfinite(values).all():
            raise ValueError('counts overflow after duplicate summation')
    if count_mode == 'integer' and np.any(values != np.rint(values)):
        raise ValueError('noninteger counts require count_mode=rounded_reference')
    if not isinstance(metadata, pd.DataFrame) or not metadata.columns.is_unique:
        raise ValueError('metadata must have unique columns')
    if set(_ids(metadata.index, 'metadata barcodes')) != set(cells):
        raise ValueError('metadata barcodes must match counts exactly')
    if not isinstance(pseudotime_column, str) or pseudotime_column not in metadata:
        raise ValueError('pseudotime_column must exist in metadata')
    meta = metadata.loc[cells].copy(deep=True)
    pt = _real_vector(meta[pseudotime_column].to_numpy(), 'pseudotime (no missing covariates allowed)')
    if not isinstance(size_factors, pd.Series) or set(_ids(size_factors.index, 'size factor barcodes')) != set(cells):
        raise ValueError('size_factors must be a barcode-indexed Series matching cells')
    sf = _real_vector(size_factors.loc[cells].to_numpy(), 'size_factors')
    if np.any(sf <= 0):
        raise ValueError('size_factors must be positive')
    return raw, genes, cells, meta, pt, sf, relative


@single_threaded
def run_monocle2_design_test(counts, metadata, *, condition_column,
                         size_factors, dispersion_function, test='condition',
                         batch_column=None, numeric_covariates=(),
                         pseudotime_column='Pseudotime', df=3,
                         gene_ids=None, cell_ids=None, relative_expression=True,
                         count_mode='integer', max_iter=100, tol=1e-9,
                         max_memory_bytes=512*1024**2):
    """Bounded fixed-size NB nested LRT; return one all-gene DataFrame.

    condition: full [1, nuisance, condition], reduced [1, nuisance].
    interaction: full [1, nuisance, B, condition, B:condition], reduced
    [1, nuisance, B, condition]. B is one pooled frozen natural spline.
    Nuisance is optional categorical batch plus explicitly numeric covariates.
    No formula evaluation, offset, random effect, imputation or cell removal.
    Invalid structural designs raise; gene fit/boundary failures retain NA.
    This is a cell-level model, not biological-replicate inference.

    Parameters
    ----------
    counts : required
        Raw genes x cells counts: DataFrame, or sparse matrix with ``gene_ids``/``cell_ids``.
    metadata : required
        Cell metadata DataFrame with barcodes exactly matching the counts.
    condition_column : required
        Required keyword. Categorical condition column (strings or explicit categorical, >= 2
        observed levels).
    size_factors : required
        Required keyword. Positive barcode-indexed Series.
    dispersion_function : required
        Required keyword. Callable mapping ``mean(round(raw))`` to dispersion alpha.
    test : default 'condition'
        ``'condition'`` or ``'interaction'``.
    batch_column : default None
        Optional categorical batch column (>= 2 observed levels) added as nuisance.
    numeric_covariates : default ()
        Tuple/list of non-categorical numeric metadata columns (no NA) added as nuisance.
    pseudotime_column : default 'Pseudotime'
        Pseudotime column; used only for ``'interaction'``.
    df : default 3
        Spline degrees of freedom for ``'interaction'`` (integer >= 1).
    gene_ids : default None
        Gene IDs for sparse counts.
    cell_ids : default None
        Cell IDs for sparse counts.
    relative_expression : default True
        If true, response is ``round(raw/size_factor)``; otherwise ``round(raw)``.
    count_mode : default 'integer'
        ``'integer'`` or ``'rounded_reference'``.
    max_iter : default 100
        Maximum Newton iterations per fit.
    tol : default 1e-09
        Positive convergence tolerance.
    max_memory_bytes : default 512 * 1024 ** 2
        Positive integer byte budget for the incremental design/fit memory estimate; exceeded
        budgets raise ``MemoryError``.

    Returns
    -------
    DataFrame indexed by ``gene_id`` with ``mean``, ``raw_rounded_mean``, ``dispersion``, ``size``,
    ``LR``, ``df``, ``p_value``, ``fdr``, ``reason``, full/reduced convergence, log-likelihood and
    iteration columns; ``attrs['design']`` and ``attrs['provenance']`` describe the models.

    Examples
    --------
    >>> from sctidy.trajectory.monocle2_smooth import run_monocle2_design_test
    >>> design_test = run_monocle2_design_test(counts_df, metadata, condition_column='condition', size_factors=size_factors, dispersion_function=dispersion_function, test='condition')
    """
    if test not in ('condition', 'interaction'):
        raise ValueError('test must be condition or interaction')
    df = _integer(df, 'df', 1)
    _integer(max_iter, 'max_iter', 1)
    budget = _integer(max_memory_bytes, 'max_memory_bytes', 1)
    if (isinstance(tol, (bool, np.bool_)) or not np.isscalar(tol) or
            not np.isrealobj(tol) or not np.isfinite(tol) or tol <= 0):
        raise ValueError('tol must be finite positive')
    if not isinstance(metadata, pd.DataFrame) or not metadata.columns.is_unique:
        raise ValueError('metadata must have unique columns')
    if isinstance(numeric_covariates, (str, bytes)) or not isinstance(numeric_covariates, (tuple, list)):
        raise ValueError('numeric_covariates must be a tuple/list of column names')
    columns = [condition_column] + ([] if batch_column is None else [batch_column]) + list(numeric_covariates)
    if test == 'interaction':
        columns.append(pseudotime_column)
    if (any(not isinstance(c, str) or not c or c not in metadata for c in columns)
            or len(set(columns)) != len(columns)):
        raise ValueError('selected design columns must exist and be distinct')
    # Conservative incremental allocation estimate, not a process RSS limit.
    # Includes copied input, design/SVD/QR/Newton workspaces and result rows;
    # never reserves genes x cells dense buffers for sparse counts.
    if not isinstance(counts, pd.DataFrame) and not sparse.issparse(counts):
        raise ValueError('counts must be a DataFrame or sparse matrix with IDs')
    ng, nc = counts.shape
    levels_bound = metadata[condition_column].nunique(dropna=False)
    batch_bound = 0 if batch_column is None else metadata[batch_column].nunique(dropna=False)
    p_bound = 1 + len(numeric_covariates) + batch_bound + levels_bound
    if test == 'interaction':
        p_bound += df * levels_bound
    copied_counts = (32*counts.nnz + 16*(ng+1) if sparse.issparse(counts)
                     else 16*ng*nc)
    estimate = int(copied_counts + 8*(24*nc*p_bound + 12*p_bound*p_bound + 32*nc)
                   + 2048*ng + 4*metadata.memory_usage(index=True, deep=True).sum())
    if estimate > budget:
        raise MemoryError(f'incremental design/fit estimate {estimate} exceeds max_memory_bytes={budget}')
    # The shared validator needs a PT column; condition tests do not read PT.
    # An isolated private column avoids changing or validating unused metadata.
    meta_input = metadata
    pt_column = pseudotime_column
    if test == 'condition':
        meta_input = metadata.copy(deep=True)
        pt_column = '__monocle2_design_unused_pt'
        while pt_column in meta_input:
            pt_column += '_'
        meta_input[pt_column] = 0.
    raw, genes, cells, meta, pt, sf, relative = _inputs(
        counts, meta_input, size_factors, dispersion_function, gene_ids, cell_ids,
        pt_column, relative_expression, count_mode)
    codes, levels = _groups(meta, cells, condition_column)
    if len(levels) < 2:
        raise ValueError('condition requires at least two observed levels')
    dummy = (codes[:, None] == np.arange(1, len(levels))).astype(float)
    nuisance = [np.ones((len(cells), 1))]
    names = ['Intercept']
    batch_levels = []
    batch_codes = None
    if batch_column is not None:
        batch_codes, batch_levels = _groups(meta, cells, batch_column)
        if len(batch_levels) < 2:
            raise ValueError('batch requires at least two observed levels')
        nuisance.append((batch_codes[:, None] == np.arange(1, len(batch_levels))).astype(float))
        names += [f'{batch_column}[{v!r}]' for v in batch_levels[1:]]
    for c in numeric_covariates:
        if isinstance(meta[c].dtype, pd.CategoricalDtype):
            raise ValueError('numeric_covariates cannot be categorical')
        v = _real_vector(meta[c].to_numpy(), f'numeric covariate {c} (no NA allowed)')
        nuisance.append(v[:, None]); names.append(c)
    base = np.column_stack(nuisance)
    cond_names = [f'{condition_column}[{v!r}]' for v in levels[1:]]
    basis = None
    if test == 'condition':
        reduced = base
        full = np.column_stack([base, dummy])
        reduced_names = names.copy()
        full_names = names + cond_names
        if any(np.sum(codes == j) < 2 for j in range(len(levels))):
            raise ValueError('insufficient_condition_support: at least two cells per level')
    else:
        if any(np.unique(pt[codes == j]).size < df+1 or np.sum(codes == j) <= df+1
               for j in range(len(levels))):
            raise ValueError('insufficient_condition_pseudotime_support')
        basis = NaturalSplineBasis(pt, df)
        B = basis.transform(pt)
        if max(pt[codes == j].min() for j in range(len(levels))) >= min(
                pt[codes == j].max() for j in range(len(levels))):
            raise ValueError('condition pseudotime ranges require positive common support')
        reduced = np.column_stack([base, B, dummy])
        full = np.column_stack([reduced] + [B*dummy[:, j, None] for j in range(dummy.shape[1])])
        spline_names = [f'ns[{j+1}]' for j in range(df)]
        reduced_names = names + spline_names + cond_names
        full_names = reduced_names + [f'{s}:{c}' for c in cond_names for s in spline_names]
    if not np.isfinite(full).all() or not np.isfinite(reduced).all():
        raise ValueError('nonfinite design')
    try:
        test_df, error = _design_check(full, reduced)
    except np.linalg.LinAlgError as exc:
        raise ValueError('design rank unavailable') from exc
    if error is not None:
        raise ValueError(f'invalid nested design: {error} (possible confounding)')
    rows = []
    for i, gene in enumerate(genes):
        x = raw.getrow(i).toarray().ravel() if sparse.issparse(raw) else raw[i].astype(float)
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            raw_mean = float(np.mean(np.rint(x)))
            y = np.rint(x/sf if relative else x)
            mean = float(y.mean())
        row = dict(mean=mean, raw_rounded_mean=raw_mean, dispersion=np.nan, size=np.nan,
                   LR=np.nan, df=test_df, p_value=np.nan, fdr=np.nan, reason=None,
                   full_converged=False, reduced_converged=False,
                   full_loglik=np.nan, reduced_loglik=np.nan,
                   full_iterations=0, reduced_iterations=0)
        if not np.isfinite(y).all() or not np.isfinite(raw_mean) or not np.isfinite(mean):
            row['reason'] = 'response_overflow'
        elif not np.any(y):
            row['reason'] = 'all_zero_boundary'
        else:
            if raw_mean == 0:
                row.update(size=np.inf, reason='source_default_size_infinite')
            else:
                try:
                    alpha = dispersion_function(raw_mean)
                    if (isinstance(alpha, (bool, np.bool_)) or np.ndim(alpha) != 0
                            or not np.isrealobj(alpha)):
                        raise ValueError('invalid scalar hint')
                    alpha = float(alpha)
                    row['dispersion'] = alpha
                    if not np.isfinite(alpha) or alpha <= 0 or not np.isfinite(1/alpha):
                        row['reason'] = 'nonpositive_or_nonfinite_dispersion'
                    else:
                        row['size'] = 1/alpha
                except (ValueError, TypeError, ArithmeticError):
                    row['reason'] = 'dispersion_hint_unavailable'
            if np.isfinite(row['size']) or np.isposinf(row['size']):
                # Factor-specific all-zero subsets have no finite log-link MLE.
                factor_codes = [codes] + ([] if batch_codes is None else [batch_codes])
                if any(not np.any(y[c == j]) for c in factor_codes for j in np.unique(c)):
                    row['reason'] = 'zero_only_factor_level_boundary'
                else:
                    fits = {}
                    for key, X in [('full', full), ('reduced', reduced)]:
                        try:
                            fits[key] = fit_monocle2_fixed_size_nb_glm(X, y, row['size'], max_iter=max_iter, tol=tol)
                        except (np.linalg.LinAlgError, FloatingPointError, OverflowError):
                            fits[key] = dict(converged=False, reason='numerical_optimization_failure',
                                             loglik=np.nan, iterations=0)
                        for field in ('converged', 'loglik', 'iterations'):
                            row[key+'_'+field] = fits[key][field]
                    if not all(f['converged'] for f in fits.values()):
                        row['reason'] = ';'.join(k+':'+f['reason'] for k, f in fits.items() if not f['converged'])
                    else:
                        lr = 2*(fits['full']['loglik']-fits['reduced']['loglik'])
                        # Only subtraction-sized roundoff is clamped, never a
                        # materially negative LR or an unconverged fit.
                        roundoff = 64*np.finfo(float).eps*(1+abs(fits['full']['loglik'])+abs(fits['reduced']['loglik']))
                        if not np.isfinite(lr) or lr < -roundoff:
                            row['reason'] = 'invalid_likelihood_ratio'
                        else:
                            row.update(LR=max(0., lr), p_value=float(chi2.sf(max(0., lr), test_df)))
        rows.append(row)
    result = pd.DataFrame(rows, index=pd.Index(genes, name='gene_id'))
    result['fdr'] = p_adjust_bh(result.p_value.to_numpy())
    result.attrs['design'] = dict(full=full, reduced=reduced, cell_ids=cells.copy(),
        full_columns=full_names, reduced_columns=reduced_names,
        full_rank=int(np.linalg.matrix_rank(full)), reduced_rank=int(np.linalg.matrix_rank(reduced)),
        condition_column=condition_column, condition_levels=list(levels),
        batch_column=batch_column, batch_levels=list(batch_levels),
        numeric_covariates=list(numeric_covariates),
        basis=None if basis is None else basis.parameters())
    result.attrs['provenance'] = dict(test=test, family='fixed_size_NB_log_link',
        response='round(raw/sf)' if relative else 'round(raw)',
        hint='dispersion_function(mean(round(raw)))', shared_size=True,
        source_default='raw_rounded_mean=0: size=Inf, distinct from unsupported alpha=0',
        full_model='1+nuisance+condition' if test == 'condition' else '1+nuisance+ns+condition+ns:condition',
        reduced_model='1+nuisance' if test == 'condition' else '1+nuisance+ns+condition',
        relative_expression=relative, count_mode=count_mode, max_iter=max_iter, tol=tol,
        bh_scope='all finite successful candidate p-values; NA retained',
        negative_lr_policy='clamp only within 64*eps*(1+abs(full_LL)+abs(reduced_LL))',
        incremental_memory_estimate=estimate, max_memory_bytes=budget,
        inference='cell-level; not independent biological replication; no trajectory refit',
        implementation='native existing NB optimizer and frozen NaturalSplineBasis; no R runtime')
    return result


def _design(basis, codes=None, n_groups=1, kind='full'):
    base = np.column_stack([np.ones(len(basis)), basis])
    if codes is None:
        return base
    dummy = (codes[:, None] == np.arange(1, n_groups)).astype(float)
    if kind == 'common':
        return base
    additive = np.column_stack([base, dummy])
    if kind == 'additive':
        return additive
    return np.column_stack([additive] + [basis*dummy[:, j, None] for j in range(n_groups-1)])


def _design_check(full, reduced):
    rf, rr = np.linalg.matrix_rank(full), np.linalg.matrix_rank(reduced)
    df = int(rf-rr)
    if rf != full.shape[1] or rr != reduced.shape[1]:
        return df, 'rank_deficient'
    if np.linalg.matrix_rank(np.column_stack([full, reduced])) != rf:
        return df, 'non_nested_design'
    if df <= 0:
        return df, 'no_test_degrees_of_freedom'
    if len(full) <= rf:
        return df, 'insufficient_cells'
    return df, None


def _run(counts, metadata, *, size_factors, dispersion_function, gene_ids, cell_ids,
         pseudotime_column, relative_expression, count_mode, df, grid_points, max_iter,
         tol, group_column=None, test=None):
    df = _integer(df, 'df', 1)
    grid_points = _integer(grid_points, 'grid_points', 2)
    _integer(max_iter, 'max_iter', 1)
    if isinstance(tol, (bool, np.bool_)) or not np.isscalar(tol) or not np.isrealobj(tol) or not np.isfinite(tol) or tol <= 0:
        raise ValueError('tol must be finite positive')
    raw, genes, cells, meta, pt, sf, relative = _inputs(
        counts, metadata, size_factors, dispersion_function, gene_ids, cell_ids,
        pseudotime_column, relative_expression, count_mode)
    codes, levels = (None, [None]) if group_column is None else _groups(meta, cells, group_column)
    n_groups = len(levels)
    structural_reason = 'single_group' if group_column is not None and n_groups < 2 else None
    basis = None
    full = reduced = None
    test_df = np.nan
    try:
        basis = NaturalSplineBasis(pt, df)
        B = basis.transform(pt)
        full = _design(B, codes, n_groups)
        reduced = (np.ones((len(pt), 1)) if codes is None else
                   _design(B, codes, n_groups, 'common' if test == 'overall' else 'additive'))
        test_df, error = _design_check(full, reduced)
        structural_reason = structural_reason or error
        if codes is not None and any(np.unique(pt[codes == j]).size < df+1 for j in range(n_groups)):
            structural_reason = structural_reason or 'insufficient_group_coverage'
    except (ValueError, np.linalg.LinAlgError) as exc:
        structural_reason = structural_reason or str(exc)
    grids = []
    grid_design = []
    if basis is not None:
        for j, label in enumerate(levels):
            mask = np.ones(len(pt), bool) if codes is None else codes == j
            t = np.linspace(pt[mask].min(), pt[mask].max(), grid_points)
            grids.append(pd.DataFrame({'Pseudotime': t, 'group': [label]*len(t)}))
            grid_design.append(_design(basis.transform(t), None if codes is None else
                                       np.full(len(t), j), n_groups))
    rows, predictions, observations, models = [], [], [], {}
    for i, gene in enumerate(genes):
        x = raw.getrow(i).toarray().ravel() if sparse.issparse(raw) else raw[i].astype(float)
        with np.errstate(over='ignore', divide='ignore', invalid='ignore'):
            raw_mean = float(np.mean(np.rint(x)))
            y = np.rint(x/sf if relative else x)
            mean = float(y.mean())
        row = dict(mean=mean, raw_rounded_mean=raw_mean, dispersion=np.nan, size=np.nan,
                   LR=np.nan, df=test_df, p_value=np.nan, fdr=np.nan, reason=structural_reason,
                   full_converged=False, reduced_converged=False,
                   full_loglik=np.nan, reduced_loglik=np.nan)
        obs = pd.DataFrame({'gene_id': gene, 'cell_id': cells, 'Pseudotime': pt,
                            'group': [None]*len(pt) if codes is None else np.asarray(levels)[codes],
                            'raw_count': x, 'response': y})
        observations.append(obs)
        fits = {'full': None, 'reduced': None}
        fitted_grid = None
        if not np.isfinite(y).all() or not np.isfinite(raw_mean) or not np.isfinite(mean):
            row['reason'] = 'response_overflow'
        elif row['reason'] is not None:
            pass
        elif not np.any(y):
            row.update(LR=0., p_value=1., reason='all_zero_boundary', full_loglik=0., reduced_loglik=0.)
            fitted_grid = [np.zeros(len(g)) for g in grids]
        else:
            if raw_mean == 0:
                row.update(size=np.inf, reason='source_default_size_infinite')
            else:
                try:
                    alpha = dispersion_function(raw_mean)
                    if isinstance(alpha, (bool, np.bool_)) or np.ndim(alpha) != 0 or not np.isrealobj(alpha):
                        raise ValueError('invalid scalar dispersion')
                    alpha = float(alpha)
                    row['dispersion'] = alpha
                    if not np.isfinite(alpha) or alpha <= 0 or not np.isfinite(1/alpha):
                        row['reason'] = 'nonpositive_or_nonfinite_dispersion'
                    else:
                        row['size'] = 1/alpha
                except (ValueError, TypeError, OverflowError, FloatingPointError):
                    row['reason'] = 'dispersion_hint_unavailable'
            if np.isfinite(row['size']) or np.isposinf(row['size']):
                if codes is not None and any(not np.any(y[codes == j]) for j in range(n_groups)):
                    row['reason'] = 'zero_only_group_boundary'
                else:
                    for key, X in [('full', full), ('reduced', reduced)]:
                        try:
                            fits[key] = fit_monocle2_fixed_size_nb_glm(X, y, row['size'], max_iter=max_iter, tol=tol)
                        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
                            fits[key] = dict(converged=False, reason='optimization_exception', loglik=np.nan)
                        row[key+'_converged'] = fits[key]['converged']
                        row[key+'_loglik'] = fits[key]['loglik']
                    if not all(fits[k]['converged'] for k in fits):
                        row['reason'] = ';'.join(k+':'+fits[k]['reason'] for k in fits if not fits[k]['converged'])
                    else:
                        lr = 2*(fits['full']['loglik']-fits['reduced']['loglik'])
                        # Only subtraction-sized roundoff is clamped (identical groups give
                        # LR ~ -1e-13); a materially negative LR stays invalid.
                        roundoff = 64*np.finfo(float).eps*(1+abs(fits['full']['loglik'])+abs(fits['reduced']['loglik']))
                        if not np.isfinite(lr) or lr < -roundoff:
                            row['reason'] = 'invalid_likelihood_ratio'
                        else:
                            row.update(LR=max(0., lr), p_value=float(chi2.sf(max(0., lr), test_df)))
                        with np.errstate(over='ignore', under='ignore'):
                            fitted_grid = [np.exp(G @ fits['full']['coefficients']) for G in grid_design]
                        if any(not np.isfinite(v).all() or np.any(v == 0) for v in fitted_grid):
                            fitted_grid = None
                            row.update(LR=np.nan, p_value=np.nan, reason='nonfinite_grid_prediction')
        if fitted_grid is not None:
            for grid, fitted in zip(grids, fitted_grid):
                predictions.append(grid.assign(gene_id=gene, fitted_mean=fitted))
        rows.append(row)
        models[gene] = fits
    statistics = pd.DataFrame(rows, index=pd.Index(genes, name='gene_id'))
    statistics['fdr'] = p_adjust_bh(statistics.p_value.to_numpy())
    full_formula = f'~sm.ns(PT,df={df})' + ('' if codes is None else '*group')
    reduced_formula = '~1' if codes is None else f'~sm.ns(PT,df={df})'+('' if test == 'overall' else '+group')
    return dict(statistics=statistics,
                predictions=pd.concat(predictions, ignore_index=True) if predictions else
                    pd.DataFrame(columns=['Pseudotime', 'group', 'gene_id', 'fitted_mean']),
                observations=pd.concat(observations, ignore_index=True), models=models,
                basis=None if basis is None else basis.parameters(),
                design=dict(full=None if full is None else full.copy(),
                            reduced=None if reduced is None else reduced.copy(), cell_ids=cells.copy()),
                parameters=dict(full_model=full_formula, reduced_model=reduced_formula,
                                test='trend' if codes is None else test, df=df,
                                group_column=group_column, group_levels=list(levels),
                                pseudotime_column=pseudotime_column, relative_expression=relative,
                                count_mode=count_mode, grid_points=grid_points, max_iter=max_iter, tol=tol),
                diagnostics=dict(family='fixed_size_negbinomial_log_link',
                                 bh_scope='all successful finite gene p-values before any filtering',
                                 alpha_zero_policy='unsupported; no size=1 or Poisson fallback',
                                 zero_group_policy='all-zero gene equal supremum; zero-only group test unavailable',
                                 extrapolation=False, r_strict_equivalence='not_claimed', beam=False))


@sctidy_io
@single_threaded
def fit_monocle2_gene_trends(counts, metadata, *, size_factors, dispersion_function,
                             gene_ids=None, cell_ids=None, pseudotime_column='Pseudotime',
                             relative_expression=True, count_mode='integer', df=3,
                             grid_points=80, max_iter=100, tol=1e-9):
    """Test ~sm.ns(PT,df=df) vs ~1, with fixed size per gene, no file writes.

    counts: genes x cells DataFrame, or sparse matrix with explicit IDs.
    Metadata and strictly positive size-factor Series match barcodes exactly.
    Missing PT/group/size/counts is an error, not a cell deletion. Unused metadata
    NA/0 stays untouched. Noninteger counts require rounded_reference explicitly.
    Response = round(raw/size_factor), hint = dispersion_function(mean(round(raw))).
    Set relative_expression=False for round(raw), not an offset model. alpha<=0 or
    unavailable hint yields NA; raw-rounded mean zero uses source default size=Inf.
    Return all-gene statistics, long NB predictions/observations, fits and design.
    No arbitrary formula, Gaussian smooth, confidence interval, or BEAM support.

    Parameters
    ----------
    counts : required
        Raw genes x cells counts: DataFrame, or sparse matrix with ``gene_ids``/``cell_ids`` (at
        least two cells).
    metadata : required
        Cell metadata DataFrame with barcodes exactly matching the counts.
    size_factors : required
        Required keyword. Positive barcode-indexed Series.
    dispersion_function : required
        Required keyword. Callable mapping raw rounded mean to dispersion alpha (> 0).
    gene_ids : default None
        Gene IDs for sparse counts.
    cell_ids : default None
        Cell IDs for sparse counts.
    pseudotime_column : default 'Pseudotime'
        Metadata column of finite pseudotime values.
    relative_expression : default True
        If true, response is ``round(raw/size_factor)``; otherwise ``round(raw)``.
    count_mode : default 'integer'
        ``'integer'`` or ``'rounded_reference'`` (non-integer counts accepted).
    df : default 3
        Natural-spline degrees of freedom (integer >= 1).
    grid_points : default 80
        Number of evenly spaced pseudotime points (integer >= 2) for the fitted-mean predictions.
    max_iter : default 100
        Maximum Newton iterations per fit.
    tol : default 1e-09
        Positive convergence tolerance.

    Returns
    -------
    dict with ``statistics`` (all genes: means, dispersion, size, ``LR``, ``df``, ``p_value``,
    ``fdr``, ``reason``, convergence and log-likelihoods), ``predictions`` (long ``Pseudotime``,
    ``group``, ``gene_id``, ``fitted_mean``), ``observations``, ``models``, ``basis``, ``design``,
    ``parameters`` and ``diagnostics``.

    Examples
    --------
    >>> from sctidy.trajectory.monocle2_smooth import fit_monocle2_gene_trends
    >>> gene_trends = fit_monocle2_gene_trends(counts_df, metadata, size_factors=size_factors, dispersion_function=dispersion_function, pseudotime_column='Pseudotime')
    """
    return _run(counts, metadata, size_factors=size_factors, dispersion_function=dispersion_function,
                gene_ids=gene_ids, cell_ids=cell_ids, pseudotime_column=pseudotime_column,
                relative_expression=relative_expression, count_mode=count_mode, df=df,
                grid_points=grid_points, max_iter=max_iter, tol=tol)


@sctidy_io
@single_threaded
def compare_monocle2_smooth_groups(counts, metadata, *, groupby,
                                    size_factors, dispersion_function, test='overall',
                                    gene_ids=None, cell_ids=None, pseudotime_column='Pseudotime',
                                    relative_expression=True, count_mode='integer', df=3,
                                    grid_points=80, max_iter=100, tol=1e-9):
    """Full ~sm.ns(PT,df=df)*group vs explicitly chosen reduced model.

    test='overall': reduced ~sm.ns(PT,df=df), tests group main + interaction.
    test='interaction': reduced ~sm.ns(PT,df=df)+group, tests interaction only.
    All observed groups share ONE pooled training basis and a fixed per-gene size.
    Each group's prediction range is restricted to its own observed PT coverage.
    Full/reduced ranks and nesting are checked; rank/coverage/fit failures stay NA.
    Labels are strings or explicit pandas categorical, not numerical slopes.
    This is not branch construction or BEAM. Other input rules match trend API.

    Parameters
    ----------
    counts : required
        Raw genes x cells counts: DataFrame, or sparse matrix with ``gene_ids``/``cell_ids``.
    metadata : required
        Cell metadata DataFrame with barcodes exactly matching the counts.
    groupby : required
        Required keyword. Group column (non-empty strings or explicit categorical, no NA).
    size_factors : required
        Required keyword. Positive barcode-indexed Series.
    dispersion_function : required
        Required keyword. Callable mapping raw rounded mean to dispersion alpha.
    test : default 'overall'
        ``'overall'`` or ``'interaction'``.
    gene_ids : default None
        Gene IDs for sparse counts.
    cell_ids : default None
        Cell IDs for sparse counts.
    pseudotime_column : default 'Pseudotime'
        Metadata column of finite pseudotime values.
    relative_expression : default True
        If true, response is ``round(raw/size_factor)``; otherwise ``round(raw)``.
    count_mode : default 'integer'
        ``'integer'`` or ``'rounded_reference'``.
    df : default 3
        Natural-spline degrees of freedom (integer >= 1).
    grid_points : default 80
        Number of evenly spaced prediction points (integer >= 2) per group.
    max_iter : default 100
        Maximum Newton iterations per fit.
    tol : default 1e-09
        Positive convergence tolerance.

    Returns
    -------
    dict with the same keys as ``fit_monocle2_gene_trends`` (``statistics``, ``predictions``,
    ``observations``, ``models``, ``basis``, ``design``, ``parameters``, ``diagnostics``).

    Examples
    --------
    >>> from sctidy.trajectory.monocle2_smooth import compare_monocle2_smooth_groups
    >>> smooth_comparison = compare_monocle2_smooth_groups(counts_df, metadata, groupby='condition', size_factors=size_factors, dispersion_function=dispersion_function, pseudotime_column='Pseudotime')
    """
    if test not in ('overall', 'interaction'):
        raise ValueError('test must be overall or interaction')
    if not isinstance(groupby, str) or not groupby:
        raise ValueError('groupby must be a nonempty column name')
    return _run(counts, metadata, size_factors=size_factors, dispersion_function=dispersion_function,
                gene_ids=gene_ids, cell_ids=cell_ids, pseudotime_column=pseudotime_column,
                relative_expression=relative_expression, count_mode=count_mode, df=df,
                grid_points=grid_points, max_iter=max_iter, tol=tol,
                group_column=groupby, test=test)
