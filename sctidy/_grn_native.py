"""Native GRNBoost2/GENIE3 per-target regressions without Dask.

Ported from arboreto 0.1.6 (Copyright (c) 2017, Thomas Moerman; BSD-3-Clause,
see licenses/arboreto/). Ported: core.py SGBM_KWARGS/RF_KWARGS, to_tf_matrix,
clean, fit_model, EarlyStopMonitor, to_feature_importances, to_links_df,
retry and infer_partial_network; algo.py grnboost2/genie3 regressor choices.
Modifications: the Dask graph/scheduler (create_graph, client scatter,
from_delayed, repartition) is replaced by an ordered per-target loop that can
be dispatched with joblib. Every target regression uses ``random_state=seed``
independently, so results do not depend on the number of workers. Sparse
inputs, xgboost/ET choices, ``limit`` and meta output are not ported.
"""
import logging

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor

LOGGER = logging.getLogger(__name__)

EARLY_STOP_WINDOW_LENGTH = 25
RF_KWARGS = {'n_jobs': 1, 'n_estimators': 1000, 'max_features': 'sqrt'}
SGBM_KWARGS = {'learning_rate': 0.01, 'n_estimators': 5000, 'max_features': 0.1, 'subsample': 0.9}
_REGRESSORS = {'grnboost2': ('GBM', SGBM_KWARGS), 'genie3': ('RF', RF_KWARGS)}
_FACTORY = {'GBM': GradientBoostingRegressor, 'RF': RandomForestRegressor}


class EarlyStopMonitor:
    """GradientBoostingRegressor monitor: stop when the mean OOB improvement
    over the trailing window becomes negative (arboreto semantics)."""

    def __init__(self, window_length=EARLY_STOP_WINDOW_LENGTH):
        self.window_length = window_length

    def window_boundaries(self, current_round):
        lo = max(0, current_round - self.window_length + 1)
        hi = current_round + 1
        return lo, hi

    def __call__(self, current_round, regressor, _):
        if current_round >= self.window_length - 1:
            lo, hi = self.window_boundaries(current_round)
            return np.mean(regressor.oob_improvement_[lo: hi]) < 0
        return False


def _oob_heuristic(regressor_type, regressor_kwargs):
    return regressor_type == 'GBM' and 'subsample' in regressor_kwargs and regressor_kwargs['subsample'] < 1.0


def to_tf_matrix(expression_matrix, gene_names, tf_names):
    tuples = [(index, gene) for index, gene in enumerate(gene_names) if gene in tf_names]
    return expression_matrix[:, [t[0] for t in tuples]], [t[1] for t in tuples]


def clean(tf_matrix, tf_matrix_gene_names, target_gene_name):
    if target_gene_name not in tf_matrix_gene_names:
        clean_tf_matrix = tf_matrix
    else:
        clean_tf_matrix = np.delete(tf_matrix, tf_matrix_gene_names.index(target_gene_name), 1)
    clean_tf_names = [tf for tf in tf_matrix_gene_names if tf != target_gene_name]
    assert clean_tf_matrix.shape[1] == len(clean_tf_names)
    return clean_tf_matrix, clean_tf_names


def fit_model(regressor_type, regressor_kwargs, tf_matrix, target_gene_expression,
              early_stop_window_length=EARLY_STOP_WINDOW_LENGTH, seed=None):
    assert tf_matrix.shape[0] == target_gene_expression.shape[0]
    regressor = _FACTORY[regressor_type](random_state=seed, **regressor_kwargs)
    if _oob_heuristic(regressor_type, regressor_kwargs):
        regressor.fit(tf_matrix, target_gene_expression, monitor=EarlyStopMonitor(early_stop_window_length))
    else:
        regressor.fit(tf_matrix, target_gene_expression)
    return regressor


def to_feature_importances(regressor_type, regressor_kwargs, trained_regressor):
    # Undo per-tree normalisation when the OOB early-stop heuristic is used.
    if _oob_heuristic(regressor_type, regressor_kwargs):
        return trained_regressor.feature_importances_ * len(trained_regressor.estimators_)
    return trained_regressor.feature_importances_


def infer_partial_network(regressor_type, regressor_kwargs, tf_matrix, tf_matrix_gene_names,
                          target_gene_name, target_gene_expression,
                          early_stop_window_length=EARLY_STOP_WINDOW_LENGTH, seed=None, max_retries=10):
    """Return (TF names, importances) of positive-importance links, importance descending."""
    clean_tf_matrix, clean_names = clean(tf_matrix, tf_matrix_gene_names, target_gene_name)
    if clean_tf_matrix.size == 0:
        # arboreto raises, retries and falls back to an empty link table.
        return [], np.empty(0, dtype=np.float64)
    for attempt in range(max_retries):
        try:
            trained = fit_model(regressor_type, regressor_kwargs, clean_tf_matrix, target_gene_expression,
                                early_stop_window_length, seed)
        except Exception as cause:  # arboreto retry(): warn, retry, then empty fallback
            LOGGER.warning("WARNING: infer_data failed for target %r Retry (%d/%d). Failure caused by %r.",
                           target_gene_name, attempt + 1, max_retries, cause)
            continue
        importances = np.asarray(to_feature_importances(regressor_type, regressor_kwargs, trained), dtype=np.float64)
        keep = importances > 0
        names = np.asarray(clean_names, dtype=object)[keep]
        values = importances[keep]
        # pandas sort_values(ascending=False) default quicksort; downstream order is
        # fully re-sorted by (importance desc, TF, target), so only the set matters.
        order = np.argsort(-values, kind='stable')
        return list(names[order]), values[order]
    return [], np.empty(0, dtype=np.float64)


def _infer_targets(regressor_type, regressor_kwargs, tf_matrix, tf_names, targets, seed):
    from threadpoolctl import threadpool_limits
    out = []
    with threadpool_limits(limits=1):
        for name, expression in targets:
            out.append((name,) + tuple(infer_partial_network(
                regressor_type, regressor_kwargs, tf_matrix, tf_names, name, expression, seed=seed)))
    return out


def infer_network(expression_matrix, gene_names, tf_names, *, method, seed, n_jobs=1):
    """Run every target regression; return (TF list, target list, importance array)."""
    regressor_type, regressor_kwargs = _REGRESSORS[method]
    tf_matrix, tf_matrix_names = to_tf_matrix(expression_matrix, gene_names, tf_names)
    targets = [(gene_names[i], expression_matrix[:, i]) for i in range(len(gene_names))]
    if n_jobs == 1:
        results = _infer_targets(regressor_type, regressor_kwargs, tf_matrix, tf_matrix_names, targets, seed)
    else:
        from joblib import Parallel, delayed
        chunks = [targets[i::n_jobs] for i in range(n_jobs)]
        parts = Parallel(n_jobs=n_jobs)(
            delayed(_infer_targets)(regressor_type, regressor_kwargs, tf_matrix, tf_matrix_names, chunk, seed)
            for chunk in chunks if chunk)
        results = [item for part in parts for item in part]
    tf, target, importance = [], [], []
    for name, names, values in results:
        tf.extend(names)
        target.extend([name] * len(names))
        importance.append(values)
    importance = np.concatenate(importance) if importance else np.empty(0, dtype=np.float64)
    return tf, target, importance
