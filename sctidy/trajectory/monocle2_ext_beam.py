"""scTidy extension: BEAM at every branch point of one Monocle 2 trajectory.

Not Monocle 2 behaviour (monocle's BEAM tests one ``branch_point`` per call).
Each branch point is tested with the unchanged replicated functions
:func:`build_monocle2_branch_dataset` and :func:`run_monocle2_branch_test`, so the
per-branch-point ``p_value``/``fdr`` equal a single-branch-point call. The
extension adds a joint BH adjustment across all (branch point, gene) tests,
a per-branch-point status table, and optional process parallelism.
"""
import numpy as np
import pandas as pd

from sctidy.trajectory._monocle2_ext_common import (
    EXTENSION_NOTE,
    check_n_jobs,
    check_trajectory,
    parallel_map,
)
from sctidy._r.stats import p_adjust_bh
from sctidy.core._boundary import sctidy_io
from sctidy.core._threads import single_threaded

_FAILURES = (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError)


def _one_branch_point(task):
    from sctidy.trajectory.monocle2_beam import build_monocle2_branch_dataset, run_monocle2_branch_test
    node = task['node']
    try:
        dataset = build_monocle2_branch_dataset(task['trajectory'], task['counts'], branch_point=node,
                                                **task['build'])
        table = run_monocle2_branch_test(dataset, **task['test'])
    except _FAILURES as error:
        return dict(node=node, status='failed', reason=f'{type(error).__name__}: {error}')
    details = table.attrs.pop('beam_details', None)
    table.attrs = {}
    ordinals = dataset['topology']['branch_points']
    hit = ordinals.loc[ordinals.node_id == node, 'ordinal']
    return dict(node=node, status='ok', reason='', table=table, details=details,
                ordinal=int(hit.iloc[0]) if len(hit) else None,
                branch_labels=list(dataset['parameters']['branch_labels']),
                n_branch_cells=len(dataset['cell_ids']))


@sctidy_io
@single_threaded
def run_monocle2_beam_all_branch_points(trajectory, counts=None, *, dispersion_function, branch_points=None,
                                        size_factors=None, gene_ids=None, cell_ids=None,
                                        progenitor_method='duplicate', stretch=True, count_mode='integer',
                                        df=3, grid_points=80, max_iter=100, tol=1e-9, n_jobs=1):
    """Run the replicated BEAM test at each principal branch point.

    scTidy extension, not Monocle 2 behaviour. ``branch_points`` lists
    principal node IDs (default: every ``trajectory_graph`` branch node, in
    that order). Other arguments are passed unchanged to
    build_monocle2_branch_dataset / run_monocle2_branch_test. A branch point whose
    dataset or test cannot be built is reported as failed with its reason; the
    others still run.

    Returns a dict: ``statistics`` (long table: branch_point, ordinal,
    gene_id, all run_monocle2_branch_test columns, the per-branch-point
    ``fdr`` exactly as monocle, plus ``fdr_all_branch_points`` = BH over
    every finite p value across branch points; failed fits stay NaN),
    ``branch_points`` (status, reason, labels, duplicated-cell count, gene and
    failed-fit counts), ``details`` (per-branch-point BEAM details:
    predictions, models, design), ``parameters`` and ``diagnostics``.

    Parameters
    ----------
    trajectory : required
        ``order_monocle2_cells`` / ``fit_monocle2_trajectory`` result.
    counts : default None
        Raw counts passed to ``build_monocle2_branch_dataset``; ``None`` uses the trajectory
        preprocessing counts.
    dispersion_function : required
        Required keyword. Callable mapping raw rounded mean to dispersion alpha; passed to
        ``run_monocle2_branch_test``.
    branch_points : default None
        List of unique principal branch node IDs; ``None`` uses every node in
        ``trajectory_graph['principal_branch_nodes']``, in that order.
    size_factors : default None
        Passed to ``build_monocle2_branch_dataset``.
    gene_ids : default None
        Passed to ``build_monocle2_branch_dataset``.
    cell_ids : default None
        Passed to ``build_monocle2_branch_dataset``.
    progenitor_method : default 'duplicate'
        Passed to ``build_monocle2_branch_dataset`` (``'duplicate'`` or ``'sequential_split'``).
    stretch : default True
        Passed to ``build_monocle2_branch_dataset``.
    count_mode : default 'integer'
        Passed to ``build_monocle2_branch_dataset``.
    df : default 3
        Passed to ``run_monocle2_branch_test``.
    grid_points : default 80
        Passed to ``run_monocle2_branch_test``.
    max_iter : default 100
        Passed to ``run_monocle2_branch_test``.
    tol : default 1e-09
        Passed to ``run_monocle2_branch_test``.
    n_jobs : default 1
        Only 1 in this release (single-threaded, see docs/DESIGN.md "Threading"); other values
        raise ``ValueError``.

    Returns
    -------
    dict with ``statistics`` (long table: ``branch_point``, ``ordinal``, ``gene_id``, all
    ``run_monocle2_branch_test`` columns, ``fdr_all_branch_points``), ``branch_points`` (status,
    reason, labels, cell/gene/failed-fit counts), ``details`` (per-branch-point BEAM details),
    ``parameters`` and ``diagnostics``.

    Examples
    --------
    >>> from sctidy.trajectory.monocle2_ext_beam import run_monocle2_beam_all_branch_points
    >>> beam_by_branch = run_monocle2_beam_all_branch_points(trajectory, dispersion_function=dispersion_function)
    """
    check_trajectory(trajectory)
    if not callable(dispersion_function):
        raise ValueError('dispersion_function must be callable')
    n_jobs = check_n_jobs(n_jobs)
    available = [str(v) for v in trajectory['trajectory_graph'].get('principal_branch_nodes', [])]
    if branch_points is None:
        nodes = available
    else:
        if isinstance(branch_points, str) or not hasattr(branch_points, '__iter__'):
            raise ValueError('branch_points must be a list of principal node IDs')
        nodes = [str(v) for v in branch_points]
        if len(set(nodes)) != len(nodes) or not set(nodes) <= set(available):
            raise ValueError(f'branch_points must be unique principal branch nodes from {available}')
    if not nodes:
        raise ValueError('trajectory has no principal branch points')
    build = dict(size_factors=size_factors, gene_ids=gene_ids, cell_ids=cell_ids,
                 progenitor_method=progenitor_method, stretch=stretch, count_mode=count_mode)
    test = dict(dispersion_function=dispersion_function, df=df, grid_points=grid_points,
                max_iter=max_iter, tol=tol)
    tasks = [dict(node=node, trajectory=trajectory, counts=counts, build=build, test=test) for node in nodes]
    outcomes = parallel_map(_one_branch_point, tasks, n_jobs)

    tables, rows, details = [], [], {}
    for out in outcomes:
        row = dict(branch_point=out['node'], status=out['status'], reason=out['reason'])
        if out['status'] == 'ok':
            table = out['table']
            failed = table.p_value.isna()
            row.update(ordinal=out['ordinal'], branch_labels=';'.join(map(str, out['branch_labels'])),
                       n_branch_cells=out['n_branch_cells'], n_genes=len(table), n_failed_fits=int(failed.sum()))
            frame = table.reset_index()
            frame.insert(0, 'ordinal', out['ordinal'])
            frame.insert(0, 'branch_point', out['node'])
            tables.append(frame)
            details[out['node']] = out['details']
        rows.append(row)
    summary = pd.DataFrame(rows, columns=['branch_point', 'status', 'reason', 'ordinal', 'branch_labels',
                                          'n_branch_cells', 'n_genes', 'n_failed_fits']).set_index('branch_point')
    if not tables:
        raise RuntimeError('BEAM failed at every branch point: ' + '; '.join(summary.reason))
    statistics = pd.concat(tables, ignore_index=True)
    joint = np.full(len(statistics), np.nan)
    finite = statistics.p_value.notna().to_numpy()
    if finite.any():
        joint[finite] = p_adjust_bh(statistics.p_value.to_numpy()[finite])
    statistics['fdr_all_branch_points'] = joint
    parameters = dict(branch_points=nodes, progenitor_method=progenitor_method, stretch=stretch,
                      count_mode=count_mode, df=df, grid_points=grid_points, max_iter=max_iter,
                      tol=tol, n_jobs=n_jobs)
    diagnostics = dict(extension=EXTENSION_NOTE,
                       per_branch_point='unchanged replicated BEAM (fdr = monocle per-call BH)',
                       joint_adjustment='BH over all finite (branch point, gene) p values; failed fits NaN',
                       biological_replicates=False)
    return dict(statistics=statistics, branch_points=summary, details=details,
                parameters=parameters, diagnostics=diagnostics)
