"""Repeated sample-grouped one-vs-rest elastic-net selection on raw AUC."""
import numbers
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from sctidy._r.glmnet_binomial import GlmnetConvergenceWarning, cv_glmnet_binomial
from sctidy._utils.checks import _positive_integral as _positive_int
from sctidy.regulon.specificity import _inputs, _bound
from sctidy.core._threads import single_threaded
from sctidy.core._boundary import sctidy_io


_REPEAT = ['cell_group', 'enet_repeat', 'regulon', 'enet_coef']
_CV = ['cell_group', 'enet_repeat', 'enet_C', 'enet_deviance', 'enet_deviance_se',
       'enet_nfolds', 'enet_intercept', 'enet_reason']
_FOLDS = ['enet_targetgroup', 'enet_repeat', 'enet_cell_id', 'enet_sample_id', 'enet_fold']
_PATH = ['cell_group', 'enet_repeat', 'enet_C', 'enet_fold', 'enet_deviance']
_CV_GLMNET = ['cell_group', 'enet_repeat', 'enet_lambda_choice', 'enet_lambda',
              'enet_deviance', 'enet_deviance_sd', 'enet_nfolds', 'enet_intercept',
              'enet_reason']
_PATH_GLMNET = ['cell_group', 'enet_repeat', 'enet_lambda', 'enet_fold', 'enet_deviance']
# Must match the select_pyscenic_elastic_net signature defaults.
_DEFAULT_CS = (.01, .1, 1., 10.)
_DEFAULT_MAX_ITER = 5000
_DEFAULT_TOL = 1e-5


def _weights(y, balanced):
    if not balanced:
        return np.ones(len(y))
    counts = np.bincount(y, minlength=2)
    return len(y) / (2 * counts[y])


def _fit(x, y, C, alpha, seed, balanced, max_iter, tol):
    weights = _weights(y, balanced)
    scaler = StandardScaler().fit(x, sample_weight=weights)
    model = LogisticRegression(penalty='elasticnet', solver='saga', l1_ratio=alpha,
        C=float(C), random_state=int(seed), max_iter=int(max_iter), tol=float(tol), n_jobs=1)
    with warnings.catch_warnings():
        # A non-converged fit is not a successful tuning observation.
        warnings.simplefilter('error', ConvergenceWarning)
        model.fit(scaler.transform(x), y, sample_weight=weights)
    return scaler, model


def _folds(y, samples, nfolds, seed):
    if len(pd.unique(samples)) < nfolds:
        return None, 'insufficient_samples'
    if any(len(pd.unique(samples[y == label])) < nfolds for label in [0, 1]):
        return None, 'insufficient_class_samples'
    # Search only fold feasibility, never fit quality; never change fold count
    # or fall back to cells. Bounded deterministic attempts handle SGKF heuristics.
    assignment = None
    for attempt in range(32):
        splitter = StratifiedGroupKFold(n_splits=nfolds, shuffle=True,
                                        random_state=(int(seed) + attempt) % (2**32))
        assignment = np.zeros(len(y), dtype=int)
        valid = True
        for k, (train, test) in enumerate(splitter.split(np.zeros((len(y), 1)), y, samples), 1):
            assignment[test] = k
            if len(np.unique(y[train])) != 2 or len(np.unique(y[test])) != 2:
                valid = False
        if valid:
            return assignment, None
    return assignment, 'invalid_grouped_folds'


def _glmnet_folds(y, samples, nfolds, rng, max_attempts=100):
    """R .psn_make_folds (sample_grouped): shuffled unique samples, round-robin.

    rng is the R stream (_r_random._RRandom) shared across groups and
    repeats, so each attempt draws sample.int(n_samples) exactly as R does.
    Validity is the R rule (both classes in every train and test split).
    """
    unique = pd.unique(samples)
    if len(unique) < nfolds:
        return None, 'insufficient_samples'
    assignment = None
    for _ in range(max_attempts):
        order = unique[np.asarray(rng.sample_int(len(unique), len(unique)), dtype=int)]
        fold_of = {sample: k % nfolds + 1 for k, sample in enumerate(order)}
        assignment = np.fromiter((fold_of[v] for v in samples), dtype=int, count=len(samples))
        if all(len(np.unique(y[assignment != k])) == 2 and len(np.unique(y[assignment == k])) == 2
               for k in range(1, nfolds + 1)):
            return assignment, None
    return assignment, 'invalid_grouped_folds'


def _glmnet_repeat(x, y, weights, foldid, alpha, selection_rule):
    """One cv.glmnet(family='binomial', type.measure='deviance') repeat.

    Coefficients come from the full-data fit at the chosen lambda, as
    coef(cv_fit, s=lambda.1se|lambda.min) in R.
    """
    with warnings.catch_warnings():
        warnings.simplefilter('error', GlmnetConvergenceWarning)
        cv = cv_glmnet_binomial(x, y.astype(float), w=weights, foldid=foldid, alpha=alpha)
    key = 'lambda_1se' if selection_rule == '1se' else 'lambda_min'
    s = cv[key]
    if not np.isfinite(s):
        raise ValueError(f'cv.glmnet returned a non-finite {key}')
    j = int(np.argmin(np.abs(cv['lambda'] - s)))
    coef = cv['coef_' + key]
    return dict(lambda_path=cv['lambda'], lam=float(s), deviance=float(cv['cvm'][j]),
                sd=float(cv['cvsd'][j]), intercept=float(coef[0]), coef=coef[1:],
                cvraw=cv['cvraw'])


def _glmnet_one(group, ri, x, y, s, ids, varying, nfolds, rng, alpha, selection_rule,
                class_balance, fold_rows, path_rows, cv):
    """Run one glmnet repeat; return coefficients or a failure reason string."""
    choice = 'lambda_1se' if selection_rule == '1se' else 'lambda_min'
    record = dict(cell_group=group, enet_repeat=ri, enet_lambda_choice=choice,
                  enet_lambda=np.nan, enet_deviance=np.nan, enet_deviance_sd=np.nan,
                  enet_nfolds=nfolds, enet_intercept=np.nan, enet_reason=None)
    reason = None
    if varying.sum() < 2:
        # glmnet needs at least two predictors; R reports the group as unfitted.
        reason = 'insufficient_nonconstant_features'
    else:
        assignment, reason = _glmnet_folds(y, s, nfolds, rng)
        if assignment is not None:
            fold_rows.extend(dict(enet_targetgroup=group, enet_repeat=ri,
                enet_cell_id=barcode, enet_sample_id=sample, enet_fold=int(fold))
                for barcode, sample, fold in zip(ids, s, assignment))
        if reason is None:
            for k in range(1, nfolds + 1):
                train = assignment != k
                if not np.any(x[train] != x[train][0]):
                    reason = 'all_predictors_constant_in_training_fold'
                    break
    if reason is None:
        try:
            fit = _glmnet_repeat(x, y, _weights(y, class_balance), assignment, alpha,
                                 selection_rule)
            if not np.isfinite(fit['coef']).all() or not np.isfinite(fit['intercept']):
                raise ValueError('nonfinite full-data fit')
            if not (np.isfinite(fit['deviance']) and np.isfinite(fit['sd'])):
                raise ValueError('nonfinite tuning deviance')
        except GlmnetConvergenceWarning:
            reason = 'solver_not_converged'
        except (ValueError, FloatingPointError) as exc:
            reason = 'numerical_fit_failure: ' + str(exc)
    if reason is None:
        for k in range(nfolds):
            for lam, dev in zip(fit['lambda_path'], fit['cvraw'][k]):
                if np.isfinite(dev):
                    path_rows.append(dict(cell_group=group, enet_repeat=ri,
                        enet_lambda=float(lam), enet_fold=k + 1, enet_deviance=float(dev)))
        record.update(enet_lambda=fit['lam'], enet_deviance=fit['deviance'],
                      enet_deviance_sd=fit['sd'], enet_intercept=fit['intercept'])
    record['enet_reason'] = reason
    cv.append(record)
    return reason if reason is not None else np.asarray(fit['coef'], dtype=float)


@sctidy_io
@single_threaded
def select_pyscenic_elastic_net(auc, metadata, *, cell_type_column='celltype',
        sample_column='sample_id', alpha=.5, n_folds=3, n_repeats=5,
        cs=(.01, .1, 1., 10.), selection_rule='1se', min_selection_frequency=.5,
        random_seed=123, class_balance=True, max_iter=5000, tol=1e-5,
        cell_policy='exact', backend='sklearn'):
    """Offer every nonconstant raw-AUC feature to each one-vs-rest selector.

    Sample IDs are mandatory; infeasible/nonconverged repeats are reported,
    never replaced by cell folds. Input must be complete; no missing-value
    imputation. Repeated-CV selection frequency describes tuning sensitivity,
    NOT held-out biological validation.

    backend='sklearn' (default): saga elastic-net LogisticRegression tuned over
    the C grid ``cs``; scaler and class weights are fitted on training folds
    only. C is sklearn's inverse penalty, not glmnet lambda.

    backend='glmnet': the R select_pyscenic_elastic_net semantics via the
    glmnet-compatible solver in _glmnet_binomial (oracle: glmnet 5.2, R 4.6.2).
    cv.glmnet over the full-data lambda path with type.measure='deviance' and
    standardize=TRUE; class weights computed once on all cells (R's
    raw_w/mean(raw_w)) and subset per fold; sample folds are R's shuffled
    round-robin assignment (up to 100 attempts) drawn from a port of R's
    default RNG after set.seed(random_seed), with cells in AUC row order and
    groups in R level order, so fold ids reproduce R's for the same input. selection_rule '1se'/'min' maps to
    lambda.1se/lambda.min. Fewer than two nonconstant features is reported as
    insufficient_nonconstant_features, as in R. cs, max_iter and tol are
    sklearn-only and must stay at their defaults. R's default nfolds is 5.

    Parameters
    ----------
    auc : required
        Cells x regulons AUC ``pandas.DataFrame`` without missing values (unique string labels).
    metadata : required
        Barcode-indexed ``pandas.DataFrame`` with exactly the same barcodes as ``auc``; at least
        two observed cell groups.
    cell_type_column : default 'celltype'
        Metadata column with the cell groups (one-vs-rest targets).
    sample_column : default 'sample_id'
        Metadata sample column used for grouped folds; required and must differ from
        ``cell_type_column``.
    alpha : default 0.5
        Elastic-net mixing in ``(0, 1]`` (L1 ratio; ``0``/ridge is rejected).
    n_folds : default 3
        Integer >= 3 number of sample-grouped folds.
    n_repeats : default 5
        Positive integer number of CV repeats per group.
    cs : default (0.01, 0.1, 1.0, 10.0)
        Nonempty distinct positive values of the sklearn inverse penalty ``C`` to tune over
        (``backend='sklearn'`` only; must stay at the default with ``'glmnet'``).
    selection_rule : default '1se'
        ``'min'`` (lowest mean CV deviance) or ``'1se'`` (strongest penalty within one standard
        error of the minimum; ``lambda.1se`` with ``'glmnet'``).
    min_selection_frequency : default 0.5
        Value in ``[0, 1]``; a regulon is selected when its nonzero-coefficient frequency across
        repeats is positive and at least this value.
    random_seed : default 123
        Integer in ``[0, 2**32)`` (below ``2**31`` for ``'glmnet'``); seeds fold assignment and
        solver per repeat (R ``set.seed`` stream for ``'glmnet'``).
    class_balance : default True
        Strict bool; ``True`` uses class-balanced cell weights.
    max_iter : default 5000
        Positive integer solver iteration limit (``'sklearn'`` only).
    tol : default 1e-05
        Positive solver tolerance (``'sklearn'`` only).
    cell_policy : default 'exact'
        Only ``'exact'`` is supported.
    backend : default 'sklearn'
        ``'sklearn'`` (saga elastic-net ``LogisticRegression`` tuned over ``cs``, scaler fitted on
        training folds) or ``'glmnet'`` (glmnet-compatible solver reproducing R ``cv.glmnet``
        semantics and fold IDs).

    Returns
    -------
    ``dict`` with keys ``df`` (per regulon x group: counts, ``enet_coef``,
    ``enet_selection_frequency``, ``enet_n_nonzero``, ``enet_selected``, ``enet_direction``,
    ``enet_constant``, ``enet_reason``), ``candidates`` (selected rows), ``regulon_names`` (list of
    selected regulons), ``repeat_coefficients``, ``cv_summary``, ``cv_path``, ``fold_assignments``,
    ``diagnostics`` (DataFrames) and ``settings`` (dict).

    Examples
    --------
    >>> from sctidy.regulon.elastic_net import select_pyscenic_elastic_net
    >>> enet_res = select_pyscenic_elastic_net(auc_matrix, cell_metadata, cell_type_column='celltype', sample_column='sample_id', n_repeats=5)
    """
    if not isinstance(backend, str) or backend not in ('sklearn', 'glmnet'):
        raise ValueError("backend must be 'sklearn' or 'glmnet'")
    if sample_column is None or sample_column == cell_type_column:
        raise ValueError('an explicit sample_column distinct from cell_type_column is required; no cell-level fallback')
    _bound(alpha, 'alpha', True)
    if alpha == 0:
        raise ValueError('alpha must be in (0,1]; ridge is not a sparse selector')
    _bound(min_selection_frequency, 'min_selection_frequency', True)
    for name, value in [('n_folds', n_folds), ('n_repeats', n_repeats), ('max_iter', max_iter)]:
        _positive_int(value, name)
    if n_folds < 3:
        raise ValueError('n_folds must be at least 3')
    _bound(tol, 'tol')
    if tol <= 0:
        raise ValueError('tol must be positive')
    if (isinstance(random_seed, (bool, np.bool_)) or not isinstance(random_seed, numbers.Integral)
            or not 0 <= random_seed < 2**32):
        raise ValueError('random_seed must be an integer in [0, 2**32)')
    if type(class_balance) is not bool:
        raise ValueError('class_balance must be bool')
    if not isinstance(selection_rule, str) or selection_rule not in ('min', '1se'):
        raise ValueError('selection_rule must be min or 1se')
    if isinstance(cs, (str, bytes)):
        raise ValueError('cs requires a nonempty sequence of positive finite real values')
    try:
        grid = list(cs)
    except TypeError as exc:
        raise ValueError('cs requires a nonempty sequence') from exc
    for c in grid:
        _bound(c, 'cs value')
        if c <= 0:
            raise ValueError('cs values must be positive')
    if not grid or len(set(grid)) != len(grid):
        raise ValueError('cs must be nonempty and distinct')
    grid = sorted(float(c) for c in grid)
    if backend == 'glmnet' and (grid != sorted(_DEFAULT_CS) or max_iter != _DEFAULT_MAX_ITER
                                or tol != _DEFAULT_TOL):
        raise ValueError("cs, max_iter and tol are sklearn-only; backend='glmnet' tunes "
                         'lambda by cv.glmnet and does not accept them')
    a, g, s, groups, samples = _inputs(auc, metadata, cell_type_column, sample_column, 1, cell_policy)
    if np.isnan(a).any():
        raise ValueError('elastic net requires complete raw AUC; explicitly resolve/subset NA upstream; no automatic imputation')
    if len(groups) < 2:
        raise ValueError('one-vs-rest selection requires at least two observed cell groups')
    if backend == 'glmnet':
        # R semantics: cells in AUC order, groups as R levels (observed factor
        # levels, else first appearance), one set.seed() stream for all draws.
        from sctidy._r.random import _RRandom
        if random_seed >= 2**31:
            raise ValueError("backend='glmnet' follows R set.seed: random_seed must be < 2**31")
        order = metadata.index.get_indexer(auc.index)
        column = metadata[cell_type_column]
        observed = set(pd.unique(g))
        groups = ([c for c in column.cat.categories if c in observed]
                  if isinstance(column.dtype, pd.CategoricalDtype) else list(pd.unique(g[order])))
        rng = _RRandom(int(random_seed))
    else:
        # Fix training order by barcode so input AUC/metadata row permutations
        # cannot alter stochastic solver updates or sample fold assignment.
        order = np.argsort(metadata.index.to_numpy())
    a, g, s = a[order], g[order], s[order]
    ids = metadata.index.to_numpy()[order]
    varying = np.any(a != a[0], axis=0)
    x = a[:, varying]
    rows, repeats, cv, fold_rows, path_rows, diagnostics = [], [], [], [], [], []
    for group in groups:
        y = (g == group).astype(int)
        coefficients = []
        failed = []
        for ri in range(1, n_repeats + 1):
            seed = (int(random_seed) + ri - 1) % (2**32)
            if backend == 'glmnet':
                coef = _glmnet_one(group, ri, x, y, s, ids, varying, n_folds, rng, alpha,
                                   selection_rule, class_balance, fold_rows, path_rows, cv)
                if isinstance(coef, str):
                    failed.append(coef)
                else:
                    coefficients.append(coef)
                    repeats.extend(dict(cell_group=group, enet_repeat=ri, regulon=reg,
                                        enet_coef=float(b))
                                   for reg, b in zip(auc.columns[varying], coef))
                continue
            assignment, reason = _folds(y, s, n_folds, seed)
            if assignment is not None:
                fold_rows.extend(dict(enet_targetgroup=group, enet_repeat=ri,
                    enet_cell_id=barcode, enet_sample_id=sample, enet_fold=int(fold))
                    for barcode, sample, fold in zip(ids, s, assignment))
            if reason is None and not varying.any():
                reason = 'no_nonconstant_features'
            if reason is None:
                for k in range(1, n_folds + 1):
                    train = assignment != k
                    if not np.any(x[train] != x[train][0]):
                        reason = 'all_predictors_constant_in_training_fold'
                        break
            losses = np.full((len(grid), n_folds), np.nan)
            chosen = deviance = se = intercept = np.nan
            if reason is None:
                try:
                    for ci, c in enumerate(grid):
                        for k in range(1, n_folds + 1):
                            train, test = assignment != k, assignment == k
                            scaler, model = _fit(x[train], y[train], c, alpha, seed,
                                                  class_balance, max_iter, tol)
                            probability = model.predict_proba(scaler.transform(x[test]))[:, 1]
                            losses[ci, k - 1] = 2 * log_loss(y[test], probability,
                                labels=[0, 1], sample_weight=_weights(y[test], class_balance))
                    means = losses.mean(axis=1)
                    errors = losses.std(axis=1, ddof=1) / np.sqrt(n_folds)
                    if not np.isfinite(means).all() or not np.isfinite(errors).all():
                        raise ValueError('nonfinite tuning losses')
                    best = int(np.argmin(means))
                    # Grid is ascending: the smallest eligible C is strongest penalty.
                    pick = best if selection_rule == 'min' else int(np.flatnonzero(means <= means[best] + errors[best])[0])
                    chosen, deviance, se = grid[pick], means[pick], errors[pick]
                    scaler, model = _fit(x, y, chosen, alpha, seed, class_balance, max_iter, tol)
                    coef = model.coef_[0] / scaler.scale_
                    intercept = float(model.intercept_[0] - np.dot(scaler.mean_, coef))
                    if not np.isfinite(coef).all() or not np.isfinite(intercept):
                        raise ValueError('nonfinite full-data fit')
                    coefficients.append(coef)
                    repeats.extend(dict(cell_group=group, enet_repeat=ri, regulon=reg, enet_coef=float(b))
                        for reg, b in zip(auc.columns[varying], coef))
                except ConvergenceWarning:
                    reason = 'solver_not_converged'
                except (ValueError, FloatingPointError) as exc:
                    # Numerical failures must be visible, not interpreted as zero signal.
                    reason = 'numerical_fit_failure: ' + str(exc)
            for ci, c in enumerate(grid):
                for k in range(n_folds):
                    if np.isfinite(losses[ci, k]):
                        path_rows.append(dict(cell_group=group, enet_repeat=ri,
                            enet_C=c, enet_fold=k + 1, enet_deviance=float(losses[ci, k])))
            if reason is not None:
                failed.append(reason)
            cv.append(dict(cell_group=group, enet_repeat=ri, enet_C=chosen,
                enet_deviance=deviance, enet_deviance_se=se, enet_nfolds=n_folds,
                enet_intercept=intercept, enet_reason=reason))
        complete = len(coefficients) == n_repeats
        matrix = np.asarray(coefficients)
        pos = 0
        for j, reg in enumerate(auc.columns):
            constant = not varying[j]
            coef = freq = np.nan
            count = pd.NA
            direction = None
            reason = ';'.join(dict.fromkeys(failed)) if failed else None
            if constant:
                coef, freq, count, direction, reason = 0., 0., 0, 'zero', 'constant'
            elif complete:
                b = matrix[:, pos]
                coef, count = float(b.mean()), int(np.count_nonzero(b))
                freq = count / n_repeats
                direction = ('mixed' if np.any(b > 0) and np.any(b < 0) else
                             'positive' if np.any(b > 0) else 'negative' if np.any(b < 0) else 'zero')
                reason = None
            if not constant:
                pos += 1
            rows.append(dict(regulon=reg, cell_group=group, enet_n_cells=len(y),
                enet_n_case=int(y.sum()), enet_n_control=int((1-y).sum()),
                enet_n_features_nonconstant=int(varying.sum()), enet_coef=coef,
                enet_selection_frequency=freq, enet_n_nonzero=count,
                enet_selected=bool(not constant and complete and freq > 0 and freq >= min_selection_frequency),
                enet_direction=direction, enet_constant=constant, enet_reason=reason))
        diagnostics.append(dict(cell_group=group, enet_n_samples=len(samples),
            enet_n_completed_repeats=len(coefficients), enet_n_requested_repeats=n_repeats,
            enet_evaluable=complete, enet_reason=';'.join(dict.fromkeys(failed)) if failed else None))
    result = pd.DataFrame(rows)
    result['enet_n_nonzero'] = pd.array(result.enet_n_nonzero, dtype='Int64')
    result['cell_group'] = result.cell_group.astype(metadata[cell_type_column].dtype)
    if backend == 'glmnet':
        common = dict(df=result, candidates=result[result.enet_selected].copy(),
            regulon_names=list(pd.unique(result.loc[result.enet_selected, 'regulon'])),
            repeat_coefficients=pd.DataFrame(repeats, columns=_REPEAT),
            cv_summary=pd.DataFrame(cv, columns=_CV_GLMNET),
            cv_path=pd.DataFrame(path_rows, columns=_PATH_GLMNET),
            fold_assignments=pd.DataFrame(fold_rows, columns=_FOLDS),
            diagnostics=pd.DataFrame(diagnostics))
        common['settings'] = dict(cell_type_column=cell_type_column, sample_column=sample_column,
            alpha=alpha, n_folds=n_folds, n_repeats=n_repeats,
            lambda_choice='lambda_1se' if selection_rule == '1se' else 'lambda_min',
            selection_rule=selection_rule, min_selection_frequency=min_selection_frequency,
            random_seed=int(random_seed), class_balance=class_balance,
            backend='glmnet', solver='_glmnet_binomial IRLS-WLS coordinate descent (glmnet 5.2 oracle)',
            fold_strategy='sample_grouped',
            preprocessing='glmnet internal weighted standardization per fit (standardize=TRUE); full-data fit for coefficients',
            weighting=('class balanced cells, computed on all cells and subset per fold'
                       if class_balance else 'equal cells'),
            cv_note='tuning only; no independent held-out performance or biological stability claim',
            penalty_note='lambda on the glmnet scale from the full-data path; fold ids from the ported R set.seed stream')
        return common
    return dict(df=result, candidates=result[result.enet_selected].copy(),
        regulon_names=list(pd.unique(result.loc[result.enet_selected, 'regulon'])),
        repeat_coefficients=pd.DataFrame(repeats, columns=_REPEAT),
        cv_summary=pd.DataFrame(cv, columns=_CV),
        cv_path=pd.DataFrame(path_rows, columns=_PATH),
        fold_assignments=pd.DataFrame(fold_rows, columns=_FOLDS),
        diagnostics=pd.DataFrame(diagnostics),
        settings=dict(cell_type_column=cell_type_column, sample_column=sample_column,
            alpha=alpha, n_folds=n_folds, n_repeats=n_repeats, Cs=grid, selection_rule=selection_rule,
            min_selection_frequency=min_selection_frequency, random_seed=int(random_seed),
            class_balance=class_balance, max_iter=max_iter, tol=tol,
            backend='sklearn/LogisticRegression/saga/elasticnet', fold_strategy='sample_grouped',
            preprocessing='training-only class-weighted StandardScaler; full-data refit for coefficients',
            weighting='class balanced cells' if class_balance else 'equal cells',
            cv_note='tuning only; no independent held-out performance or biological stability claim',
            penalty_note='C is sklearn inverse penalty; not glmnet lambda; no exact glmnet equivalence'))
