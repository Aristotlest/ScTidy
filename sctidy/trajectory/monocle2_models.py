"""Gene-wise unpenalized formula models; no R objects or implicit family fallback.

Formula evaluation is deliberately restricted to columns, C(), Q(), and ns().
See docs/MONOCLE2_PYTHON_CORE.md for response scales and boundary semantics.
"""
from __future__ import annotations

import ast
import warnings

import numpy as np
import pandas as pd
import patsy
from scipy import sparse
from scipy.optimize import minimize, minimize_scalar, linprog
from scipy.special import expit, gammaln, log_ndtr
from scipy.stats import chi2

from sctidy.trajectory.monocle2_preprocessing import _ids
from sctidy._r.stats import p_adjust_bh
from sctidy.trajectory.monocle2_smooth import (
    NaturalSplineBasis,
    fit_monocle2_fixed_size_nb_glm,
    _design_check,
)
from sctidy.core._threads import single_threaded
from sctidy.core._boundary import sctidy_io

__all__ = ['fit_monocle2_models', 'predict_monocle2_models', 'run_monocle2_model_tests']
_FAMILIES = ('nb_fixed', 'nb_estimated', 'gaussian', 'binomial', 'poisson', 'tobit')


def _formula(formula, metadata, extrapolate):
    if not isinstance(formula, str) or not formula.lstrip().startswith('~'):
        raise ValueError('formula must be a one-sided Python/patsy formula beginning with ~')
    desc = patsy.ModelDesc.from_formula(formula)
    if desc.lhs_termlist:
        raise ValueError('response is supplied separately')
    # Patsy parses formula operators; validate every remaining Python expression
    # before it ever reaches eval. No attributes, indexing, arbitrary calls or globals.
    def check(node):
        if isinstance(node, ast.Name):
            if node.id not in metadata.columns:
                raise ValueError(f'unknown covariate: {node.id}')
        elif isinstance(node, ast.Constant):
            if not isinstance(node.value, (str, int, float)) or isinstance(node.value, bool):
                raise ValueError('unsupported formula literal')
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            name = node.func.id
            if name not in ('C', 'Q', 'ns'):
                raise ValueError('only C(), Q(), ns() are supported formula functions')
            if name == 'Q':
                if (len(node.args) != 1 or node.keywords or not isinstance(node.args[0], ast.Constant)
                        or node.args[0].value not in metadata.columns):
                    raise ValueError('Q() requires a literal existing column name')
            else:
                if len(node.args) != 1 or any(k.arg != 'df' for k in node.keywords) or (name == 'C' and node.keywords):
                    raise ValueError('use C(column) or ns(column, df=positive_integer)')
                check(node.args[0])
                for k in node.keywords:
                    if not isinstance(k.value, ast.Constant) or type(k.value.value) is not int or k.value.value < 1:
                        raise ValueError('ns df must be a positive integer literal')
        else:
            raise ValueError('unsupported or unsafe formula expression')
    for term in desc.rhs_termlist:
        for factor in term.factors:
            check(ast.parse(factor.code, mode='eval').body)

    class NS:
        def memorize_chunk(self, x, df=3):
            self.basis = NaturalSplineBasis(np.asarray(x), df=df)

        def memorize_finish(self):
            pass

        def transform(self, x, df=3):
            x = np.asarray(x, dtype=float)
            if not extrapolate:
                return self.basis.transform(x)
            lo, hi = self.basis.boundary
            z = np.clip(x, lo, hi)
            b = self.basis.transform(z)
            for boundary, mask in ((lo, x < lo), (hi, x > hi)):
                if np.any(mask):
                    derivative = self.basis._bs(boundary, nu=1)[1:] @ self.basis.transform_matrix
                    b[mask] += (x[mask]-boundary)[:, None]*derivative
            return b

    env = patsy.EvalEnvironment([{'C': patsy.builtins.C, 'Q': patsy.builtins.Q,
                                  'ns': patsy.stateful_transform(NS)}])
    # Reject metadata that shadows an allowed function.
    if set(metadata.columns) & {'C', 'Q', 'ns'}:
        raise ValueError('reserved metadata names C/Q/ns must be renamed')
    design = patsy.dmatrix(desc, metadata, eval_env=env, NA_action='raise', return_type='dataframe')
    if not np.isfinite(design.to_numpy()).all():
        raise ValueError('design contains nonfinite values')
    return design


def _input(expression, metadata, gene_ids, cell_ids, max_dense_bytes):
    if isinstance(expression, pd.DataFrame):
        if gene_ids is not None or cell_ids is not None:
            raise ValueError('DataFrame supplies its own IDs')
        genes, cells = _ids(expression.index, 'genes'), _ids(expression.columns, 'cells')
        raw = expression.to_numpy(copy=False)
    elif sparse.issparse(expression):
        genes, cells = _ids(gene_ids, 'genes'), _ids(cell_ids, 'cells')
        # Validate the original dtype/data before any lossy float conversion.
        if expression.dtype.kind not in 'iuf' or not np.isfinite(expression.tocoo(copy=True).data).all():
            raise ValueError('expression must contain finite real nonboolean values')
        raw = expression.astype(float).tocsr(copy=True)
        raw.sum_duplicates()
    else:
        raise ValueError('expression must be a DataFrame or sparse matrix with explicit IDs')
    if raw.shape != (len(genes), len(cells)) or not len(genes) or not len(cells):
        raise ValueError('expression shape and IDs disagree or empty input')
    values = raw.data if sparse.issparse(raw) else raw
    if values.dtype.kind not in 'iuf' or not np.isfinite(values).all():
        raise ValueError('expression must contain finite real nonboolean values')
    if not isinstance(metadata, pd.DataFrame) or not metadata.columns.is_unique:
        raise ValueError('metadata must be a DataFrame with unique columns')
    if set(_ids(metadata.index, 'metadata cells')) != set(cells):
        raise ValueError('metadata cells must match expression exactly')
    if isinstance(max_dense_bytes, bool) or not isinstance(max_dense_bytes, int) or max_dense_bytes <= 0:
        raise ValueError('max_dense_bytes must be a positive integer')
    if 8*len(cells) > max_dense_bytes:
        raise MemoryError('one dense gene exceeds max_dense_bytes')
    return raw, genes, cells, metadata.loc[cells].copy(deep=True)


def _aligned_vector(value, cells, name, positive=False):
    if not isinstance(value, pd.Series) or set(_ids(value.index, name)) != set(cells):
        raise ValueError(f'{name} must be a Series exactly matching cells')
    a = value.loc[cells].to_numpy()
    if a.dtype.kind not in 'iuf' or not np.isfinite(a).all() or (positive and np.any(a <= 0)):
        raise ValueError(f'invalid {name}')
    return a.astype(float)


def _finite_real_scalar(value):
    a = np.asarray(value)
    return a.ndim == 0 and a.dtype.kind in 'iuf' and bool(np.isfinite(a))


def _failed(reason, **extra):
    return dict(converged=False, reason=reason, coefficients=None, fitted=None,
                loglik=np.nan, **extra)


def _separated(X, y, trials):
    # Existence of a nonzero weak separating direction, including quasi-separation.
    pure = (y == 0) | (y == trials)
    A = X[pure]*np.where(y[pure] == 0, -1., 1.)[:, None]
    if not len(A):
        return False
    mixed = X[~pure]
    result = linprog(np.zeros(X.shape[1]), A_ub=np.vstack([-A, -A.sum(axis=0)]),
                     b_ub=np.r_[np.zeros(len(A)), -1.],
                     A_eq=mixed if len(mixed) else None,
                     b_eq=np.zeros(len(mixed)) if len(mixed) else None,
                     bounds=[(None, None)]*X.shape[1], method='highs')
    # Feasibility LP: optimal means a separating direction exists, infeasible
    # means none does. Any other solver status is a failure, never "not separated".
    if result.status == 0:
        return True
    if result.status == 2:
        return False
    raise RuntimeError(f'separation_check_failure: HiGHS status {result.status} ({result.message})')


def _fit(X, y, family, size, trials, censor_limit, max_iter, tol):
    n, p = X.shape
    if np.linalg.matrix_rank(X) != p:
        return _failed('rank_deficient')
    if n <= p:
        return _failed('insufficient_cells')
    if family in ('nb_fixed', 'poisson'):
        if not np.any(y):
            # Supremum loglik is zero, but no finite coefficient MLE exists.
            # Keep the fit/LRT NA rather than inventing a size or coefficients.
            return _failed('all_zero_boundary', boundary_loglik=0.)
        out = fit_monocle2_fixed_size_nb_glm(X, y, size if family == 'nb_fixed' else np.inf,
                                   max_iter=max_iter, tol=tol)
        out.update(size=size if family == 'nb_fixed' else np.inf, n_parameters=p)
        return out
    if family == 'nb_estimated':
        if not np.any(y):
            return _failed('all_zero_boundary')
        def profile(logsize):
            fit = fit_monocle2_fixed_size_nb_glm(X, y, np.exp(logsize), max_iter=max_iter, tol=tol)
            return -fit['loglik'] if fit['converged'] else np.inf
        opt = minimize_scalar(profile, bounds=(-12., 18.), method='bounded',
                              options={'xatol': 1e-7, 'maxiter': max_iter})
        poisson = fit_monocle2_fixed_size_nb_glm(X, y, np.inf, max_iter=max_iter, tol=tol)
        if opt.x > 17.5 or (poisson['converged'] and -opt.fun <= poisson['loglik'] + 1e-7):
            return _failed('estimated_size_infinite_boundary', size=np.inf,
                           boundary_loglik=poisson['loglik'], n_parameters=p+1)
        if opt.x < -11.5:
            return _failed('estimated_size_lower_search_boundary')
        if not opt.success or not np.isfinite(opt.fun):
            return _failed('size_profile_failed')
        out = fit_monocle2_fixed_size_nb_glm(X, y, np.exp(opt.x), max_iter=max_iter, tol=tol)
        out.update(size=float(np.exp(opt.x)), n_parameters=p+1)
        return out
    if family == 'gaussian':
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        residual = y-X@beta
        sigma2 = float(residual@residual/n)
        if np.linalg.norm(residual) <= np.finfo(float).eps*max(X.shape)*max(1., np.linalg.norm(y)):
            return _failed('zero_sigma_boundary')
        return dict(converged=True, reason=None, coefficients=beta, fitted=X@beta,
                    sigma=np.sqrt(sigma2), loglik=-n/2*(np.log(2*np.pi*sigma2)+1), n_parameters=p+1)
    if family == 'binomial':
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            try:
                separated = _separated(X, y, trials)
            except RuntimeError as exc:
                return _failed('separation_check_failure', solver_error=str(exc))
            if separated:
                return _failed('complete_or_quasi_separation')
        import statsmodels.api as sm
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            result = sm.GLM(np.c_[y, trials-y], X, family=sm.families.Binomial()).fit(
                maxiter=max_iter, tol=tol)
        if not result.converged or any('separation' in str(w.message).lower() for w in caught):
            return _failed('binomial_nonconvergence_or_separation')
        eta = X@result.params
        ll = np.sum(gammaln(trials+1)-gammaln(y+1)-gammaln(trials-y+1)
                    -y*np.logaddexp(0, -eta)-(trials-y)*np.logaddexp(0, eta))
        return dict(converged=True, reason=None, coefficients=np.asarray(result.params),
                    fitted=expit(eta), loglik=float(ll), n_parameters=p)
    # Left-censored Gaussian on log10 expression; zeros are censored, never log(0).
    censored = y <= 10.**censor_limit
    if censored.all():
        return _failed('all_censored_boundary')
    z = np.full(n, censor_limit, dtype=float)
    z[~censored] = np.log10(y[~censored])
    Q, R = np.linalg.qr(X, mode='reduced')
    start_beta = np.linalg.lstsq(Q, z, rcond=None)[0]
    start_sigma = np.std(z-Q@start_beta)
    if start_sigma <= np.finfo(float).eps:
        return _failed('zero_sigma_boundary')
    def objective(theta):
        mu, sigma = Q@theta[:-1], np.exp(theta[-1])
        u = (z-mu)/sigma
        a = (censor_limit-mu[censored])/sigma
        logcdf = log_ndtr(a)
        mills = np.exp(-0.5*a*a-0.5*np.log(2*np.pi)-logcdf)
        ll = np.sum(-np.log(sigma)-0.5*np.log(2*np.pi)-0.5*u[~censored]**2)+logcdf.sum()
        score_mu = u/sigma
        score_mu[censored] = -mills/sigma
        score_scale = u*u-1
        score_scale[censored] = -a*mills
        return -float(ll), -np.r_[Q.T@score_mu, score_scale.sum()]
    with np.errstate(over='ignore', divide='ignore', invalid='ignore'):
        opt = minimize(objective, np.r_[start_beta, np.log(start_sigma)], jac=True,
                       method='BFGS', options={'gtol': tol, 'maxiter': max_iter})
    if not np.isfinite(opt.fun) or np.max(np.abs(opt.jac)) > max(1e-6, tol*10):
        return _failed('tobit_optimizer_failed', optimizer_message=str(opt.message))
    beta = np.linalg.solve(R, opt.x[:-1])
    return dict(converged=True, reason=None, coefficients=beta, fitted=10.**(X@beta),
                sigma=float(np.exp(opt.x[-1])), loglik=-float(opt.fun), n_parameters=p+1,
                censored_count=int(censored.sum()))


@sctidy_io
@single_threaded
def fit_monocle2_models(expression, metadata, formula='~ ns(Pseudotime, df=3)', *,
                        family='nb_fixed', size=None, dispersion_function=None,
                        size_factors=None, relative_expression=True, trials=None, censor_limit=None,
                        gene_ids=None, cell_ids=None, allow_extrapolation=False,
                        max_iter=200, tol=1e-9, max_dense_bytes=256*1024**2):
    """Fit each gene independently. Return models/coefficients/statistics/design/metadata/parameters.

    NB response is round(raw / size_factor), or round(raw) if relative_expression=False.
    A fixed dispersion function is evaluated at mean(round(raw)), never normalized data.
    Binomial requires binary data or explicit integer trials (successes in expression).
    Tobit requires an explicit finite left censor limit on the log10 scale.

    Parameters
    ----------
    expression : required
        Genes x cells DataFrame, or SciPy sparse matrix with ``gene_ids``/``cell_ids``; finite real
        values (non-negative except for Gaussian).
    metadata : required
        Cell metadata DataFrame with unique columns and barcodes exactly matching the expression
        columns; columns named ``C``, ``Q`` or ``ns`` are rejected.
    formula : default '~ ns(Pseudotime, df=3)'
        One-sided patsy formula using metadata columns, ``C(column)``, ``Q('column name')`` and
        ``ns(column, df=positive_int)`` (natural spline basis); other functions are rejected.
    family : default 'nb_fixed'
        One of ``'nb_fixed'``, ``'nb_estimated'``, ``'gaussian'``, ``'binomial'``, ``'poisson'``,
        ``'tobit'``.
    size : default None
        ``'nb_fixed'`` only: positive finite NB size shared by all genes. Exactly one of ``size``
        and ``dispersion_function`` is required for ``'nb_fixed'``.
    dispersion_function : default None
        ``'nb_fixed'`` only: callable mapping ``mean(round(raw))`` to a positive dispersion alpha;
        size is ``1/alpha`` per gene. Invalid values mark that gene ``invalid_dispersion_hint``.
    size_factors : default None
        NB only: positive barcode-indexed Series; required when ``relative_expression=True``,
        rejected for other families.
    relative_expression : default True
        Boolean; NB only: divide raw values by size factors before rounding.
    trials : default None
        Binomial only: integer barcode-indexed Series of trials (expression holds successes);
        ``None`` means binary responses.
    censor_limit : default None
        Tobit only (required): finite log10 left-censoring limit; values ``<= 10**censor_limit``
        (including 0) are censored.
    gene_ids : default None
        Gene IDs for sparse input; not allowed with a DataFrame.
    cell_ids : default None
        Cell IDs for sparse input; not allowed with a DataFrame.
    allow_extrapolation : default False
        Boolean; if true, ``ns()`` terms are extended linearly beyond the training boundary (using
        the boundary first derivative); otherwise out-of-range ``ns()`` values raise.
    max_iter : default 200
        Positive integer iteration limit for the optimisers.
    tol : default 1e-09
        Positive convergence tolerance.
    max_dense_bytes : default 256 * 1024 ** 2
        Positive integer byte budget checked for a single dense gene, the design, metadata
        workspace and the coefficient table; exceeded budgets raise ``MemoryError``.

    Returns
    -------
    dict with ``models`` (per-gene fit dicts), ``coefficients`` (genes x design columns),
    ``statistics`` (``converged``, ``reason``, ``loglik``, ``n_parameters``, ``size``, ``sigma``),
    ``design`` (``matrix``, ``info``, ``rank``), ``metadata`` and ``parameters``.

    Examples
    --------
    >>> from sctidy.trajectory.monocle2_models import fit_monocle2_models
    >>> model_fit = fit_monocle2_models(counts_df, metadata, '~ ns(Pseudotime, df=3)', dispersion_function=dispersion_function, size_factors=size_factors)
    """
    if family not in _FAMILIES:
        raise ValueError(f'family must be one of {_FAMILIES}')
    if type(relative_expression) is not bool or type(allow_extrapolation) is not bool:
        raise ValueError('relative_expression and allow_extrapolation must be bool')
    if type(max_iter) is not int or max_iter < 1 or not _finite_real_scalar(tol) or tol <= 0:
        raise ValueError('invalid optimizer controls')
    raw, genes, cells, meta = _input(expression, metadata, gene_ids, cell_ids, max_dense_bytes)
    if 8*len(cells)*max(1, len(meta.columns)) > max_dense_bytes:
        raise MemoryError('metadata/design workspace exceeds budget')
    design = _formula(formula, meta, allow_extrapolation)
    X = design.to_numpy()
    if X.nbytes > max_dense_bytes:
        raise MemoryError('design exceeds max_dense_bytes')
    if not X.shape[1]:
        raise ValueError('empty design is unsupported')
    nb = family.startswith('nb_')
    sf = np.ones(len(cells))
    if nb and relative_expression:
        if size_factors is None:
            raise ValueError('NB relative_expression=True requires explicit size_factors')
        sf = _aligned_vector(size_factors, cells, 'size_factors', True)
    if not nb and size_factors is not None:
        raise ValueError('size_factors apply only to NB, not other families')
    if family == 'nb_fixed':
        if (size is None) == (dispersion_function is None):
            raise ValueError('provide exactly one of size or dispersion_function for fixed NB')
        if dispersion_function is not None and not callable(dispersion_function):
            raise ValueError('dispersion_function must be callable')
        if size is not None and (not _finite_real_scalar(size) or size <= 0):
            raise ValueError('size must be positive finite; use family=poisson explicitly')
    elif size is not None or dispersion_function is not None:
        raise ValueError('fixed size/dispersion_function is only for nb_fixed; estimated NB fits size separately')
    t = np.ones(len(cells))
    if family == 'binomial' and trials is not None:
        t = _aligned_vector(trials, cells, 'trials', True)
        if np.any(t != np.rint(t)):
            raise ValueError('trials must be integer')
    elif trials is not None:
        raise ValueError('trials applies only to binomial')
    if family == 'tobit':
        if (not _finite_real_scalar(censor_limit)
                or not np.log10(np.nextafter(0., 1.)) <= censor_limit <= np.log10(np.finfo(float).max)):
            raise ValueError('Tobit needs a finite, representable log10 censor_limit')
    elif censor_limit is not None:
        raise ValueError('censor_limit applies only to Tobit')
    if 8*len(genes)*X.shape[1] > max_dense_bytes:
        raise MemoryError('coefficient table exceeds max_dense_bytes; fit in gene batches')
    models, rows = {}, []
    coefficients = pd.DataFrame(np.nan, index=genes, columns=design.columns)
    for i, gene in enumerate(genes):
        y = raw.getrow(i).toarray().ravel() if sparse.issparse(raw) else np.array(raw[i], dtype=float, copy=True)
        if family != 'gaussian' and np.any(y < 0):
            raise ValueError('negative responses are only permitted for gaussian')
        gene_size = size
        if nb:
            hint_mean = float(np.rint(y).mean())
            y = np.rint(y/sf)
            # A zero response is a boundary, not an invitation to evaluate hint(0).
            if dispersion_function is not None and np.any(y):
                try:
                    dispersion = dispersion_function(hint_mean)
                    if not _finite_real_scalar(dispersion) or dispersion <= 0:
                        raise ValueError('invalid dispersion')
                    gene_size = 1/float(dispersion)
                    if not np.isfinite(gene_size) or gene_size <= 0:
                        raise ValueError('invalid reciprocal dispersion')
                except (ValueError, ArithmeticError) as exc:
                    # Only numeric/domain failures belong to this gene. Syntax,
                    # programming errors and process interrupts must propagate.
                    models[gene] = _failed('invalid_dispersion_hint', hint_error=type(exc).__name__)
                    rows.append(dict(gene_id=gene, converged=False, reason='invalid_dispersion_hint', loglik=np.nan,
                                     n_parameters=np.nan, size=np.nan, sigma=np.nan))
                    continue
        if family == 'poisson' and np.any(y != np.rint(y)):
            raise ValueError('Poisson requires integer counts, without implicit rounding or normalization')
        if family == 'binomial' and (np.any(y != np.rint(y)) or np.any(y > t)):
            raise ValueError('binomial requires binary responses or explicit successes/trials; no thresholding')
        try:
            out = _fit(X, y, family, gene_size, t, censor_limit, max_iter, tol)
        except (FloatingPointError, np.linalg.LinAlgError) as exc:
            out = _failed(type(exc).__name__)
        # Training fitted vectors are transient: prediction is explicit/budgeted,
        # never retain a dense genes-by-cells response matrix inside the models.
        out.pop('fitted', None)
        models[gene] = out
        if out['converged']:
            coefficients.loc[gene] = out['coefficients']
        rows.append(dict(gene_id=gene, converged=out['converged'], reason=out['reason'],
                         loglik=out['loglik'], n_parameters=out.get('n_parameters', np.nan),
                         size=out.get('size', np.nan), sigma=out.get('sigma', np.nan)))
    return dict(models=models, coefficients=coefficients, statistics=pd.DataFrame(rows).set_index('gene_id'),
                design=dict(matrix=design.copy(), info=design.design_info, rank=int(np.linalg.matrix_rank(X))),
                metadata=meta, parameters=dict(formula=formula, family=family, relative_expression=relative_expression,
                    censor_limit=censor_limit, allow_extrapolation=allow_extrapolation, max_iter=max_iter,
                    tol=tol, max_dense_bytes=max_dense_bytes, response_scale='probability' if family == 'binomial'
                    else '10^latent_log10_location' if family == 'tobit' else 'response'))


@single_threaded
def predict_monocle2_models(result, newdata=None, *, response_type='response', max_dense_bytes=None):
    """Return gene x sample predictions; failed genes remain NA in original order.

    Tobit response is 10**latent Gaussian location (not a censored mean or a
    lognormal arithmetic mean). Binomial response is probability, deliberately
    correcting the source responseMatrix's inappropriate 10**prediction path.

    Parameters
    ----------
    result : required
        Result dict of ``fit_monocle2_models``.
    newdata : default None
        Sample metadata DataFrame (unique columns and IDs) containing the formula columns; ``None``
        uses the training metadata.
    response_type : default 'response'
        ``'response'`` (mean scale) or ``'link'`` (linear predictor).
    max_dense_bytes : default None
        Positive integer byte budget for the prediction output; ``None`` uses the fit's
        ``max_dense_bytes``.

    Returns
    -------
    pandas DataFrame, genes (original order) x newdata samples.

    Examples
    --------
    >>> from sctidy.trajectory.monocle2_models import predict_monocle2_models
    >>> predictions = predict_monocle2_models(model_fit, response_type='response')
    """
    if response_type not in ('response', 'link'):
        raise ValueError('response_type must be response or link')
    meta = result['metadata'] if newdata is None else newdata
    if not isinstance(meta, pd.DataFrame) or not meta.columns.is_unique:
        raise ValueError('newdata must be a DataFrame with unique columns')
    cells = _ids(meta.index, 'prediction samples')
    budget = result['parameters']['max_dense_bytes'] if max_dense_bytes is None else max_dense_bytes
    if type(budget) is not int or budget <= 0:
        raise ValueError('max_dense_bytes must be a positive integer')
    if 8*len(result['models'])*len(cells) > budget:
        raise MemoryError('prediction output exceeds budget; predict in gene/sample batches')
    X = np.asarray(patsy.build_design_matrices([result['design']['info']], meta, NA_action='raise')[0])
    if not np.isfinite(X).all():
        raise ValueError('prediction design contains nonfinite values')
    predictions = np.full((len(result['models']), len(cells)), np.nan)
    family = result['parameters']['family']
    for i, out in enumerate(result['models'].values()):
        if out['converged']:
            eta = X@out['coefficients']
            if response_type == 'response':
                eta = expit(eta) if family == 'binomial' else 10.**eta if family == 'tobit' else np.exp(eta) if family in ('nb_fixed', 'nb_estimated', 'poisson') else eta
            predictions[i] = eta
    return pd.DataFrame(predictions, index=result['coefficients'].index.copy(), columns=cells)


@sctidy_io
@single_threaded
def run_monocle2_model_tests(expression, metadata, full_formula, reduced_formula, *,
                         return_detail=False, fdr_cutoff=None, **kwargs):
    """Nested per-gene ML likelihood-ratio test; BH before optional filtering.

    Both hypotheses use the same response/family, but estimated NB size and
    Gaussian/Tobit sigma are each independently estimated under H0 and H1.
    No between-family comparisons, random effects or repeated-patient inference.

    Parameters
    ----------
    expression : required
        Expression matrix, as in ``fit_monocle2_models``.
    metadata : required
        Cell metadata, as in ``fit_monocle2_models``.
    full_formula : required
        Full one-sided formula.
    reduced_formula : required
        Reduced formula, nested in the full design with a positive rank difference.
    return_detail : default False
        Boolean; if true also return both fits.
    fdr_cutoff : default None
        Optional value in [0, 1]; keep only genes with ``fdr <= fdr_cutoff`` (BH).
    **kwargs
        Forwarded to both ``fit_monocle2_models`` calls (e.g. ``family``, ``size``,
        ``size_factors``, ``gene_ids``, ``cell_ids``).

    Returns
    -------
    DataFrame indexed by ``gene_id`` with ``statistic``, ``df``, ``p_value``, ``fdr``, ``reason``,
    ``full_loglik``, ``reduced_loglik``, ``full_n_parameters``, ``reduced_n_parameters``; with
    ``return_detail=True``, dict with ``statistics``, ``full`` and ``reduced``.

    Examples
    --------
    >>> from sctidy.trajectory.monocle2_models import run_monocle2_model_tests
    >>> model_tests = run_monocle2_model_tests(counts_df, metadata, '~ ns(Pseudotime, df=3)', '~ 1', dispersion_function=dispersion_function, size_factors=size_factors)
    """
    if type(return_detail) is not bool:
        raise ValueError('return_detail must be bool')
    if fdr_cutoff is not None and (not _finite_real_scalar(fdr_cutoff) or
            not 0 <= fdr_cutoff <= 1):
        raise ValueError('fdr_cutoff must be between 0 and 1')
    # Reject design errors before costly per-gene fitting.
    _, _, _, meta = _input(expression, metadata, kwargs.get('gene_ids'), kwargs.get('cell_ids'),
                           kwargs.get('max_dense_bytes', 256*1024**2))
    extrap = kwargs.get('allow_extrapolation', False)
    full_design = _formula(full_formula, meta, extrap)
    reduced_design = _formula(reduced_formula, meta, extrap)
    df, reason = _design_check(full_design.to_numpy(), reduced_design.to_numpy())
    if reason:
        raise ValueError(reason)
    full = fit_monocle2_models(expression, metadata, full_formula, **kwargs)
    reduced = fit_monocle2_models(expression, metadata, reduced_formula, **kwargs)
    rows = []
    for gene, f in full['models'].items():
        r = reduced['models'][gene]
        why = None
        if not f['converged'] or not r['converged']:
            why = f"full:{f['reason']};reduced:{r['reason']}"
        lr = 2*(f['loglik']-r['loglik']) if why is None else np.nan
        if np.isfinite(lr) and lr < -1e-7*(1+abs(r['loglik'])):
            why, lr = 'negative_likelihood_ratio', np.nan
        if np.isfinite(lr):
            lr = max(0., lr)
        rows.append(dict(gene_id=gene, statistic=lr, df=df, p_value=float(chi2.sf(lr, df)) if np.isfinite(lr) else np.nan,
                         reason=why, full_loglik=f['loglik'], reduced_loglik=r['loglik'],
                         full_n_parameters=f.get('n_parameters', np.nan), reduced_n_parameters=r.get('n_parameters', np.nan)))
    table = pd.DataFrame(rows).set_index('gene_id')
    table['fdr'] = np.nan
    success = table.p_value.notna()
    table.loc[success, 'fdr'] = p_adjust_bh(table.loc[success, 'p_value'].to_numpy())
    if fdr_cutoff is not None:
        table = table.loc[table.fdr <= fdr_cutoff].copy()
    return dict(statistics=table, full=full, reduced=reduced) if return_detail else table
