"""scTidy extension: resampling stability of a Monocle 2 DDRTree trajectory.

Not Monocle 2 behaviour and not validated against an R oracle. Each resample
re-runs the unchanged replicated pipeline (:func:`fit_monocle2_trajectory`) on
a random cell subset (and optionally a random subset of the reference ordering
genes), then compares pseudotime, State and topology with the reference run.
Nothing is filtered, refitted in place or saved; the reference is not changed.
"""
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import kendalltau, spearmanr

from sctidy.trajectory._monocle2_ext_common import (
    EXTENSION_NOTE,
    check_fraction,
    check_int,
    check_n_jobs,
    check_nonnegative,
    check_trajectory,
    parallel_map,
)
from sctidy.core._boundary import sctidy_io
from sctidy.core._threads import single_threaded

_RESERVED_KWARGS = {'ordering_genes', 'gene_ids', 'cell_ids', 'root_cell', 'root_state',
                    'reverse', 'random_seed'}
_FAILURES = (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError)


def _matrix(counts, gene_ids, cell_ids):
    if isinstance(counts, pd.DataFrame):
        if gene_ids is not None or cell_ids is not None:
            raise ValueError('gene_ids/cell_ids apply only to sparse or array counts')
        return counts, counts.index, counts.columns
    if gene_ids is None or cell_ids is None:
        raise ValueError('sparse or array counts require explicit gene_ids and cell_ids')
    genes, cells = pd.Index(gene_ids), pd.Index(cell_ids)
    if counts.shape != (len(genes), len(cells)):
        raise ValueError('counts shape must be genes x cells matching gene_ids/cell_ids')
    return counts, genes, cells


def _normalized(pt):
    pt = np.asarray(pt, dtype=float)
    top = np.nanmax(pt)
    if not np.isfinite(top) or top <= 0:
        raise ValueError('pseudotime must have a positive finite maximum')
    return pt / top


def _state_mapping(run_states, reference_states):
    """Majority map each run State onto a reference State (ties: first sorted label)."""
    table = pd.crosstab(run_states, reference_states)
    return {state: sorted(row[row == row.max()].index, key=str)[0] for state, row in table.iterrows()}


def _one_run(task):
    from sctidy.trajectory.monocle2_trajectory import fit_monocle2_trajectory
    out = dict(run=task['run'], status='ok', reason='', n_cells=len(task['cells']),
               n_ordering_genes=len(task['genes']), ddrtree_seed=task['seed'],
               root_cell=task['root_cell'], root_policy=task['root_policy'])
    try:
        result = fit_monocle2_trajectory(task['counts'], task['metadata'], ordering_genes=task['genes'],
                                         gene_ids=task['gene_ids'], cell_ids=task['cell_ids'],
                                         root_cell=task['root_cell'], random_seed=task['seed'],
                                         **task['kwargs'])
    except _FAILURES as error:
        out.update(status='failed', reason=f'{type(error).__name__}: {error}')
        return out
    cells = result['cells']
    out.update(Pseudotime=pd.Series(_normalized(cells.Pseudotime), index=cells.index),
               State=cells.State.copy(),
               n_branch_points=len(result['trajectory_graph']['principal_branch_nodes']),
               converged=bool(result['ddrtree']['converged']), n_iter=int(result['ddrtree']['n_iter']))
    return out


@sctidy_io
@single_threaded
def assess_monocle2_trajectory_stability(counts, metadata, reference, *, gene_ids=None, cell_ids=None,
                                         n_resamples=20, cell_fraction=0.8, gene_fraction=1.0,
                                         vary_ddrtree_seed=True, random_seed=0, trajectory_kwargs=None,
                                         max_pseudotime_iqr=0.1, min_state_agreement=0.8,
                                         min_inclusions=5, n_jobs=1):
    """Resample cells (and optionally ordering genes) and re-run the replicated trajectory.

    scTidy extension, not Monocle 2 behaviour. ``reference`` is the
    :func:`fit_monocle2_trajectory` result being assessed; ``counts``/``metadata``
    are the inputs it was built from. ``trajectory_kwargs`` must repeat the
    non-default runner arguments used for the reference (for example
    ``min_cells``); ordering genes, IDs, root and seed are set here.

    Each resample draws ``round(cell_fraction * n_cells)`` cells without
    replacement and, if ``gene_fraction < 1``, that fraction of the reference
    ordering genes. The reference root cell is used when drawn; otherwise the
    drawn cell with the smallest reference pseudotime is the root (recorded as
    ``root_policy``). ``vary_ddrtree_seed`` draws a new DDRTree seed per
    resample; False reuses the reference seed. Pseudotime is divided by its
    per-run maximum before comparison, so values are on [0, 1]. Run States are
    matched to reference States by majority overlap.

    Returns a dict: ``cells`` (per-cell inclusion count, normalized pseudotime
    quantiles/IQR/SD, State agreement and explicit flags), ``runs`` (per-run
    status, Spearman/Kendall vs reference, State ARI and agreement,
    branch-point count, DDRTree convergence), ``pseudotime_samples`` (cells x
    runs, NaN where not drawn or failed), ``summary``, ``parameters`` and
    ``diagnostics``. Failed resamples are reported with their reason; at least
    one must succeed.

    Parameters
    ----------
    counts : required
        Counts the reference was built from, genes x cells: DataFrame, or sparse/array with
        ``gene_ids``/``cell_ids``.
    metadata : required
        Cell metadata DataFrame indexed by cell ID; must contain all reference cells.
    reference : required
        ``fit_monocle2_trajectory`` result being assessed.
    gene_ids : default None
        Gene IDs for sparse or array counts (not allowed with a DataFrame).
    cell_ids : default None
        Cell IDs for sparse or array counts (not allowed with a DataFrame).
    n_resamples : default 20
        Number of resamples (integer >= 2).
    cell_fraction : default 0.8
        Fraction of reference cells drawn per resample, in (0, 1); must leave at least 3 cells.
    gene_fraction : default 1.0
        Fraction of reference ordering genes drawn per resample, in (0, 1] (at least 2 genes; 1
        uses all).
    vary_ddrtree_seed : default True
        Draw a new DDRTree seed per resample; ``False`` reuses the reference seed.
    random_seed : default 0
        Seed for cell/gene/seed draws (integer >= 0).
    trajectory_kwargs : default None
        Dict repeating non-default ``fit_monocle2_trajectory`` arguments used for the reference;
        cannot set ``ordering_genes``, ``gene_ids``, ``cell_ids``, ``root_cell``, ``root_state``,
        ``reverse`` or ``random_seed``.
    max_pseudotime_iqr : default 0.1
        Cells with normalized pseudotime IQR above this are flagged ``unstable_pseudotime``
        (non-negative).
    min_state_agreement : default 0.8
        Cells with State agreement below this are flagged ``unstable_state`` (in [0, 1]).
    min_inclusions : default 5
        Cells drawn fewer times are flagged ``insufficient_inclusions`` (integer in [1,
        ``n_resamples``]).
    n_jobs : default 1
        Only 1 in this release (single-threaded, see docs/DESIGN.md "Threading"); other values
        raise ``ValueError``.

    Returns
    -------
    dict with ``cells`` (per-cell inclusion count, pseudotime quantiles/IQR/SD, State agreement and
    flags), ``runs`` (per-run status, Spearman/Kendall vs reference, State ARI and agreement,
    branch-point count, convergence), ``pseudotime_samples`` (cells x runs, NaN where not drawn or
    failed), ``summary``, ``parameters`` and ``diagnostics``.

    Examples
    --------
    >>> from sctidy.trajectory.monocle2_ext_stability import assess_monocle2_trajectory_stability
    >>> stability = assess_monocle2_trajectory_stability(counts_df, metadata, trajectory, n_resamples=20, random_seed=0)
    """
    from sklearn.metrics import adjusted_rand_score
    ref_cells = check_trajectory(reference)
    if 'ordering_genes' not in reference or 'parameters' not in reference:
        raise ValueError('reference must be a fit_monocle2_trajectory result')
    if not isinstance(metadata, pd.DataFrame):
        raise ValueError('metadata must be a DataFrame indexed by cell ID')
    matrix, genes, cells = _matrix(counts, gene_ids, cell_ids)
    n_resamples = check_int(n_resamples, 'n_resamples', 2)
    cell_fraction = check_fraction(cell_fraction, 'cell_fraction', allow_one=False)
    gene_fraction = check_fraction(gene_fraction, 'gene_fraction')
    random_seed = check_int(random_seed, 'random_seed', 0)
    min_inclusions = check_int(min_inclusions, 'min_inclusions', 1, n_resamples)
    max_pseudotime_iqr = check_nonnegative(max_pseudotime_iqr, 'max_pseudotime_iqr')
    min_state_agreement = check_nonnegative(min_state_agreement, 'min_state_agreement')
    if min_state_agreement > 1:
        raise ValueError('min_state_agreement must be in [0, 1]')
    n_jobs = check_n_jobs(n_jobs)
    if not isinstance(vary_ddrtree_seed, (bool, np.bool_)):
        raise ValueError('vary_ddrtree_seed must be boolean')
    if not isinstance(trajectory_kwargs, (dict, type(None))):
        raise ValueError('trajectory_kwargs must be a dict or None')
    kwargs = dict(trajectory_kwargs or {})
    if _RESERVED_KWARGS & kwargs.keys():
        raise ValueError(f'trajectory_kwargs cannot set {sorted(_RESERVED_KWARGS & kwargs.keys())}')

    ref_ids = pd.Index(ref_cells.index)
    if not ref_ids.isin(cells).all() or not ref_ids.isin(metadata.index).all():
        raise ValueError('reference cells must all be present in counts and metadata')
    ref_pt = pd.Series(_normalized(ref_cells.Pseudotime), index=ref_ids)
    ref_state = ref_cells.State
    ordering = list(reference['ordering_genes'])
    root = reference['trajectory_graph']['cell_root']
    n_draw = int(round(cell_fraction * len(ref_ids)))
    if n_draw < 3:
        raise ValueError('cell_fraction leaves fewer than 3 cells per resample')
    n_gene_draw = max(2, int(round(gene_fraction * len(ordering))))
    ref_seed = reference['parameters'].get('random_seed', 42)
    rng = np.random.default_rng(random_seed)
    position = pd.Series(np.arange(len(cells)), index=cells)
    tasks = []
    for run in range(n_resamples):
        drawn = ref_ids[np.sort(rng.choice(len(ref_ids), n_draw, replace=False))]
        run_genes = (ordering if n_gene_draw >= len(ordering) else
                     [ordering[i] for i in np.sort(rng.choice(len(ordering), n_gene_draw, replace=False))])
        seed = int(rng.integers(0, 2**31 - 1)) if vary_ddrtree_seed else ref_seed
        if root in drawn:
            run_root, policy = root, 'reference_root'
        else:
            run_root, policy = ref_pt.loc[drawn].idxmin(), 'min_reference_pseudotime'
        columns = position.loc[drawn].to_numpy()
        if isinstance(matrix, pd.DataFrame):
            sub, sub_genes, sub_cells = matrix.iloc[:, columns], None, None
        else:
            sub = (matrix.tocsc()[:, columns] if sparse.issparse(matrix) else np.asarray(matrix)[:, columns])
            sub_genes, sub_cells = genes, drawn
        tasks.append(dict(run=run, counts=sub, metadata=metadata.loc[drawn], genes=run_genes,
                          gene_ids=sub_genes, cell_ids=sub_cells, cells=drawn, seed=seed,
                          root_cell=run_root, root_policy=policy, kwargs=kwargs))
    outcomes = parallel_map(_one_run, tasks, n_jobs)

    samples = pd.DataFrame(np.nan, index=ref_ids, columns=pd.RangeIndex(n_resamples, name='run'))
    agree = pd.DataFrame(np.nan, index=ref_ids, columns=samples.columns)
    rows = []
    for out in outcomes:
        row = {k: out[k] for k in ('run', 'status', 'reason', 'n_cells', 'n_ordering_genes',
                                    'ddrtree_seed', 'root_cell', 'root_policy')}
        if out['status'] == 'ok':
            pt, state = out['Pseudotime'], out['State']
            shared = pt.index.intersection(ref_ids)
            samples.loc[shared, out['run']] = pt.loc[shared].to_numpy()
            mapping = _state_mapping(state.loc[shared], ref_state.loc[shared])
            mapped = state.loc[shared].map(mapping)
            hit = (mapped.to_numpy() == ref_state.loc[shared].to_numpy()).astype(float)
            agree.loc[shared, out['run']] = hit
            row.update(spearman=float(spearmanr(pt.loc[shared], ref_pt.loc[shared])[0]),
                       kendall_tau=float(kendalltau(pt.loc[shared], ref_pt.loc[shared])[0]),
                       state_ari=float(adjusted_rand_score(ref_state.loc[shared].astype(str),
                                                           state.loc[shared].astype(str))),
                       state_agreement=float(hit.mean()), n_states=int(state.nunique()),
                       n_branch_points=out['n_branch_points'], converged=out['converged'],
                       n_iter=out['n_iter'])
        rows.append(row)
    runs = pd.DataFrame(rows).set_index('run')
    ok = runs.status == 'ok'
    if not ok.any():
        raise RuntimeError('every resample failed; see the per-run reasons: ' +
                           '; '.join(runs.reason.unique()[:3]))
    included = samples.notna().sum(axis=1)
    quantiles = samples.quantile([.05, .25, .5, .75, .95], axis=1).T
    table = pd.DataFrame({
        'reference_pseudotime': ref_pt, 'reference_State': ref_state,
        'n_inclusions': included,
        'pseudotime_median': quantiles[.5], 'pseudotime_q05': quantiles[.05],
        'pseudotime_q95': quantiles[.95], 'pseudotime_iqr': quantiles[.75] - quantiles[.25],
        'pseudotime_sd': samples.std(axis=1, ddof=1),
        'state_agreement': agree.mean(axis=1)}, index=ref_ids)
    enough = table.n_inclusions >= min_inclusions
    table['insufficient_inclusions'] = ~enough
    table['unstable_pseudotime'] = enough & (table.pseudotime_iqr > max_pseudotime_iqr)
    table['unstable_state'] = enough & (table.state_agreement < min_state_agreement)
    table['flagged'] = table[['insufficient_inclusions', 'unstable_pseudotime', 'unstable_state']].any(axis=1)
    good = runs[ok]
    n_ref_branch = len(reference['trajectory_graph']['principal_branch_nodes'])
    summary = dict(n_resamples=n_resamples, n_succeeded=int(ok.sum()), n_failed=int((~ok).sum()),
                   spearman_median=float(good.spearman.median()), spearman_min=float(good.spearman.min()),
                   kendall_tau_median=float(good.kendall_tau.median()),
                   state_ari_median=float(good.state_ari.median()),
                   reference_n_branch_points=n_ref_branch,
                   fraction_same_n_branch_points=float((good.n_branch_points == n_ref_branch).mean()),
                   fraction_converged=float(good.converged.mean()),
                   fraction_cells_flagged=float(table.flagged.mean()),
                   fraction_cells_unstable_pseudotime=float(table.unstable_pseudotime.mean()),
                   fraction_cells_unstable_state=float(table.unstable_state.mean()))
    parameters = dict(n_resamples=n_resamples, cell_fraction=cell_fraction, gene_fraction=gene_fraction,
                      vary_ddrtree_seed=bool(vary_ddrtree_seed), random_seed=random_seed,
                      trajectory_kwargs=kwargs, max_pseudotime_iqr=max_pseudotime_iqr,
                      min_state_agreement=min_state_agreement, min_inclusions=min_inclusions,
                      n_jobs=n_jobs)
    diagnostics = dict(extension=EXTENSION_NOTE, method='cell (and optional ordering-gene) subsampling '
                       'without replacement; full replicated pipeline re-run per resample',
                       pseudotime_scale='divided by per-run maximum', state_matching='majority overlap',
                       root_policy='reference root if drawn, else drawn cell with minimum reference pseudotime',
                       interpretation='stability under resampling, not a confidence interval for a true '
                                      'biological ordering')
    return dict(cells=table, runs=runs, pseudotime_samples=samples, summary=summary,
                parameters=parameters, diagnostics=diagnostics)
