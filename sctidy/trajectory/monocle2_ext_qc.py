"""scTidy extension: diagnostic report for a Monocle 2 DDRTree trajectory.

Not Monocle 2 behaviour and not validated against an R oracle. Every check is
computed from an existing trajectory result (and optional stability / gene-test
results) with explicit thresholds. Flags are warnings about this run, not a
verdict that the biology is right or wrong; nothing is filtered or refitted.
"""
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from sctidy.trajectory._monocle2_ext_common import (
    EXTENSION_NOTE,
    check_fraction,
    check_int,
    check_nonnegative,
    check_trajectory,
)
from sctidy.core._boundary import sctidy_io
from sctidy.core._threads import single_threaded


def _gene_test_summary(name, table):
    if not isinstance(table, pd.DataFrame):
        raise ValueError(f'gene_tests[{name!r}] must be a DataFrame')
    if 'status' in table:
        failed = table.status.astype(str).str.upper() != 'OK'
    elif 'p_value' in table:
        failed = table.p_value.isna()
    else:
        raise ValueError(f'gene_tests[{name!r}] needs a status or p_value column')
    reasons = table.loc[failed, 'reason'].astype(str).value_counts() if 'reason' in table else pd.Series(dtype=int)
    attrs_failed = table.attrs.get('failed_genes')
    return dict(test=name, n_genes=len(table), n_failed=int(failed.sum()),
                fraction_failed=float(failed.mean()) if len(table) else np.nan,
                failure_reasons='; '.join(f'{k} ({v})' for k, v in reasons.items()),
                attrs_failed_genes=None if attrs_failed is None else len(attrs_failed))


@sctidy_io
@single_threaded
def diagnose_monocle2_trajectory(trajectory, *, stability=None, gene_tests=None, n_neighbors=15,
                                 min_state_cells=10, projection_error_mad_multiplier=3.0,
                                 min_neighbor_state_agreement=0.7,
                                 max_local_pseudotime_deviation=0.1,
                                 min_stability_spearman=0.8, min_stability_same_topology=0.8):
    """Collect convergence, topology, local-consistency, stability and fit-failure checks.

    scTidy extension, not Monocle 2 behaviour. ``trajectory`` is a
    :func:`fit_monocle2_trajectory` result (an ordering-only result skips the
    DDRTree and expression-space checks, reported as not available).
    ``stability`` is an :func:`assess_monocle2_trajectory_stability` result and
    ``gene_tests`` a dict of named per-gene result tables (``status`` or
    ``p_value`` column; ``reason`` used when present), e.g. the trajectory's
    ``differential_test`` or a BEAM table.

    Expression-space checks use the trajectory's own preprocessed ordering-gene
    expression (cells as points, Euclidean kNN, independent of the DDRTree
    embedding): kNN graph components, per-cell fraction of neighbours in the
    same State, and |pseudotime - neighbour median| / pseudotime range. High
    projection error is median + ``projection_error_mad_multiplier`` x scaled
    MAD. Returns a dict with ``checks`` (check, value, threshold, flagged;
    NA = informational), ``cells`` (per-cell diagnostics), ``gene_tests``,
    ``flags`` (names of flagged checks), ``parameters`` and ``diagnostics``.

    Parameters
    ----------
    trajectory : required
        ``fit_monocle2_trajectory`` result (or ordering-only ``order_monocle2_cells`` result).
    stability : default None
        Optional ``assess_monocle2_trajectory_stability`` result.
    gene_tests : default None
        Optional dict of named per-gene DataFrames with a ``status`` or ``p_value`` column
        (``reason`` used when present), e.g. the trajectory's ``differential_test`` or a BEAM
        table.
    n_neighbors : default 15
        Integer >= 1; neighbours per cell in the expression kNN graph (capped at n_cells - 1).
    min_state_cells : default 10
        Integer >= 1; the smallest State is flagged when below this size.
    projection_error_mad_multiplier : default 3.0
        Non-negative k in ``median + k x 1.4826 x MAD`` for high projection error.
    min_neighbor_state_agreement : default 0.7
        Fraction in (0, 1]; flag when mean neighbour State agreement is lower.
    max_local_pseudotime_deviation : default 0.1
        Non-negative; flag when median ``abs(pt - neighbour median pt) / pt range`` is higher.
    min_stability_spearman : default 0.8
        Non-negative; flag when the stability median Spearman correlation is lower.
    min_stability_same_topology : default 0.8
        Fraction in (0, 1]; flag when the fraction of resamples with the same number of branch
        points is lower.

    Returns
    -------
    dict with ``checks`` (indexed by check: ``value``, ``threshold``, ``flagged``, ``note``),
    ``cells`` (per-cell diagnostics), ``gene_tests`` (summary table), ``flags`` (names of flagged
    checks), ``parameters`` and ``diagnostics``.

    Examples
    --------
    >>> from sctidy.trajectory.monocle2_ext_qc import diagnose_monocle2_trajectory
    >>> diagnostics = diagnose_monocle2_trajectory(trajectory, n_neighbors=15)
    """
    from sklearn.metrics import silhouette_score
    from sklearn.neighbors import NearestNeighbors
    cells = check_trajectory(trajectory)
    n_neighbors = check_int(n_neighbors, 'n_neighbors', 1)
    min_state_cells = check_int(min_state_cells, 'min_state_cells', 1)
    mad_k = check_nonnegative(projection_error_mad_multiplier, 'projection_error_mad_multiplier')
    min_agree = check_fraction(min_neighbor_state_agreement, 'min_neighbor_state_agreement')
    max_dev = check_nonnegative(max_local_pseudotime_deviation, 'max_local_pseudotime_deviation')
    min_rho = check_nonnegative(min_stability_spearman, 'min_stability_spearman')
    min_topology = check_fraction(min_stability_same_topology, 'min_stability_same_topology')
    if gene_tests is not None and not isinstance(gene_tests, dict):
        raise ValueError('gene_tests must be a dict of named DataFrames or None')
    checks = []

    def add(check, value, threshold=None, flagged=pd.NA, note=''):
        checks.append(dict(check=check, value=value, threshold=threshold, flagged=flagged, note=note))

    fit = trajectory.get('ddrtree')
    if isinstance(fit, dict) and 'converged' in fit:
        history = np.asarray(fit.get('objective_vals', []), dtype=float)
        change = (abs(history[-1] - history[-2]) / max(1.0, abs(history[-2]))
                  if history.size >= 2 else np.nan)
        add('ddrtree_converged', bool(fit['converged']), True, not bool(fit['converged']),
            'stopped by max_iter before the relative-objective tolerance' if not fit['converged'] else '')
        add('ddrtree_n_iter', int(fit['n_iter']))
        add('ddrtree_final_relative_objective_change', float(change))
    else:
        add('ddrtree_converged', 'not_available', note='ordering-only result')

    pt = cells.Pseudotime.to_numpy(float)
    state = cells.State
    sizes = state.value_counts()
    graph = trajectory['trajectory_graph']
    add('n_states', int(sizes.size))
    add('n_branch_points', len(graph.get('principal_branch_nodes', [])))
    add('n_terminal_nodes', len(graph.get('terminal_nodes', [])))
    add('min_state_size', int(sizes.min()), min_state_cells, bool(sizes.min() < min_state_cells),
        f'smallest State: {sizes.idxmin()}')

    table = pd.DataFrame({'Pseudotime': pt, 'State': state.to_numpy()}, index=cells.index)
    if 'projection_error' in cells:
        error = cells.projection_error.to_numpy(float)
        median = np.median(error)
        mad = 1.4826 * np.median(np.abs(error - median))
        cutoff = median + mad_k * mad
        table['projection_error'] = error
        table['high_projection_error'] = error > cutoff
        add('fraction_high_projection_error', float(table.high_projection_error.mean()), float(cutoff),
            note='diagnostic only; no cell is removed')

    expression = trajectory.get('preprocessing', {}).get('expression') if isinstance(
        trajectory.get('preprocessing'), dict) else None
    if isinstance(expression, pd.DataFrame) and set(cells.index) <= set(expression.columns):
        points = expression.loc[:, cells.index].T.to_numpy(float)
        k = min(n_neighbors, len(points) - 1)
        if k < 1:
            raise ValueError('at least two cells are required for neighbour checks')
        index = NearestNeighbors(n_neighbors=k + 1).fit(points).kneighbors(points, return_distance=False)
        neighbours = np.array([row[row != i][:k] for i, row in enumerate(index)])
        rows = np.repeat(np.arange(len(points)), k)
        adjacency = sparse.coo_matrix((np.ones(rows.size), (rows, neighbours.ravel())),
                                      shape=(len(points),) * 2)
        n_components = int(connected_components(adjacency, directed=True, connection='weak')[0])
        labels = state.to_numpy()
        span = float(np.ptp(pt)) if np.ptp(pt) > 0 else 1.0
        table['neighbor_state_agreement'] = (labels[neighbours] == labels[:, None]).mean(axis=1)
        table['local_pseudotime_deviation'] = np.abs(pt - np.median(pt[neighbours], axis=1)) / span
        add('expression_knn_components', n_components, 1, n_components > 1,
            f'{k}-NN graph in preprocessed ordering-gene space')
        add('mean_neighbor_state_agreement', float(table.neighbor_state_agreement.mean()), min_agree,
            bool(table.neighbor_state_agreement.mean() < min_agree))
        add('median_local_pseudotime_deviation', float(table.local_pseudotime_deviation.median()), max_dev,
            bool(table.local_pseudotime_deviation.median() > max_dev))
        if 2 <= sizes.size < len(points):
            add('state_silhouette', float(silhouette_score(points, labels.astype(str),
                                                           sample_size=min(len(points), 5000),
                                                           random_state=0)),
                note='Euclidean, preprocessed ordering-gene space')
    else:
        add('expression_knn_components', 'not_available', note='no preprocessed expression in trajectory')

    if stability is not None:
        if not isinstance(stability, dict) or 'summary' not in stability:
            raise ValueError('stability must be an assess_monocle2_trajectory_stability result')
        s = stability['summary']
        add('stability_spearman_median', s['spearman_median'], min_rho, bool(s['spearman_median'] < min_rho))
        add('stability_fraction_same_n_branch_points', s['fraction_same_n_branch_points'], min_topology,
            bool(s['fraction_same_n_branch_points'] < min_topology))
        add('stability_state_ari_median', s['state_ari_median'])
        add('stability_fraction_cells_flagged', s['fraction_cells_flagged'])
        add('stability_failed_resamples', s['n_failed'], 0, bool(s['n_failed'] > 0))
        extra = stability['cells'].reindex(cells.index)
        table['stability_flagged'] = extra.flagged
        table['stability_pseudotime_iqr'] = extra.pseudotime_iqr
        table['stability_state_agreement'] = extra.state_agreement

    tests = [_gene_test_summary(name, frame) for name, frame in (gene_tests or {}).items()]
    tests = pd.DataFrame(tests, columns=['test', 'n_genes', 'n_failed', 'fraction_failed',
                                         'failure_reasons', 'attrs_failed_genes']).set_index('test')
    for name, row in tests.iterrows():
        add(f'gene_test_failures:{name}', int(row.n_failed), note=row.failure_reasons)

    checks = pd.DataFrame(checks, columns=['check', 'value', 'threshold', 'flagged', 'note']).set_index('check')
    flags = [name for name, value in checks.flagged.items() if value is True]
    parameters = dict(n_neighbors=n_neighbors, min_state_cells=min_state_cells,
                      projection_error_mad_multiplier=mad_k,
                      min_neighbor_state_agreement=min_agree,
                      max_local_pseudotime_deviation=max_dev, min_stability_spearman=min_rho,
                      min_stability_same_topology=min_topology)
    return dict(checks=checks, cells=table, gene_tests=tests, flags=flags, parameters=parameters,
                diagnostics=dict(extension=EXTENSION_NOTE,
                                 thresholds='user-adjustable screening thresholds, not calibrated cut-offs'))
