"""Descriptive branch metrics; independent rewrite of Monocle2 BEAM.R mathematics.

Not BEAM significance. No R objects, persistence, or implicit trajectory workflow.
Reference: monocle-release BEAM.R (Artistic-2.0), calABCs/calILRs/
detectBifurcationPoint. Known source indexing/NA edge defects are not reproduced.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.interpolate import BSpline
from sctidy.trajectory.monocle2_smooth import _design
from sctidy.trajectory.monocle2_preprocessing import _integer, _number, _flag
from sctidy.core._threads import single_threaded
from sctidy.core._boundary import sctidy_io

__all__ = ['calculate_monocle2_abcs', 'calculate_monocle2_ilrs',
           'detect_monocle2_bifurcation_points']


def _details(source, dispersion_function=None):
    if isinstance(source, pd.DataFrame):
        if 'beam_details' in source.attrs:
            return source.attrs['beam_details']
        return source
    if not isinstance(source, dict):
        raise ValueError('source must be branch dataset, fitted details, or prediction long table')
    if 'models' in source:
        return source
    if 'counts' in source and 'metadata' in source:
        if dispersion_function is None:
            raise ValueError('branch dataset requires dispersion_function or reuse BEAM details')
        from sctidy.trajectory.monocle2_beam import run_monocle2_branch_test
        return run_monocle2_branch_test(source, dispersion_function=dispersion_function).attrs['beam_details']
    raise ValueError('unrecognized fitted source')


def _basis_predict(parameters, t, reference=False):
    """Frozen VGAM coordinates; linear natural continuation only by explicit opt-in."""
    lo, hi = parameters['boundary']
    knots = np.r_[np.repeat(lo, 4), parameters['knots'], np.repeat(hi, 4)]
    bs = BSpline(knots, np.eye(len(knots)-4), 3, extrapolate=False)
    if not reference and (np.any(t < lo) or np.any(t > hi)):
        raise ValueError('prediction outside frozen training boundary')
    inside = np.clip(t, lo, hi)
    B = bs(inside)[:, 1:]
    if reference:
        B += (t-inside)[:, None]*bs(inside, nu=1)[:, 1:]
    return B @ parameters['transform']


def _curves(source, *, num=100, grid=None, mode='observed', branches=None,
            dispersion_function=None):
    num = _integer(num, 'n_grid_points', 2)
    if mode not in ('observed', 'reference'):
        raise ValueError('mode must be observed or reference')
    d = _details(source, dispersion_function)
    is_long = isinstance(d, pd.DataFrame)
    pred = d if is_long else d['predictions']
    required = {'gene_id', 'group', 'Pseudotime', 'fitted_mean'}
    if not isinstance(pred, pd.DataFrame) or not required <= set(pred):
        raise ValueError('predictions require gene_id/group/pseudotime/fitted_mean')
    levels = list(pd.unique(pred.group)) if is_long else list(d['parameters']['group_levels'])
    if len(levels) != 2 or any(pd.isna(x) for x in levels):
        raise ValueError('exactly two nonmissing branch levels required')
    labels = levels if branches is None else list(branches)
    if len(labels) != 2 or len(set(labels)) != 2 or set(labels) != set(levels):
        raise ValueError('branches must order the two existing branch labels')
    obs = pred if is_long else d['observations']
    coverage = []
    for label in labels:
        times = np.asarray(obs.loc[obs.group == label, 'Pseudotime'], float)
        if not len(times) or not np.isfinite(times).all():
            raise ValueError('nonfinite or empty branch time coverage')
        coverage.append((float(times.min()), float(times.max())))
    lo, hi = max(x[0] for x in coverage), min(x[1] for x in coverage)
    if mode == 'reference':
        lo, hi = 0., max(x[1] for x in coverage)
        if is_long:
            raise ValueError('reference extrapolation requires fitted models/basis, not interpolated long data')
    if hi <= lo:
        raise ValueError('branches have no positive common pseudotime coverage')
    t = np.linspace(lo, hi, num) if grid is None else np.asarray(grid)
    if (t.ndim != 1 or t.dtype.kind not in 'iuf' or len(t) < 2
            or not np.isfinite(t).all() or np.any(np.diff(t) <= 0)):
        raise ValueError('grid must be strictly increasing finite real times (at least two)')
    t = t.astype(float, copy=True)
    if t[0] < lo or t[-1] > hi:
        raise ValueError('grid exceeds permitted prediction range')
    genes = list(pd.unique(pred.gene_id)) if is_long else list(d['models'])
    if not genes or any(pd.isna(g) for g in genes):
        raise ValueError('nonmissing unique gene IDs required')
    values, reasons = [], {}
    for label in labels:
        matrix = np.full((len(genes), len(t)), np.nan)
        G = None
        if not is_long and d['basis'] is not None:
            B = _basis_predict(d['basis'], t, mode == 'reference')
            G = _design(B, np.full(len(t), levels.index(label)), 2)
        for i, gene in enumerate(genes):
            if is_long:
                p = pred.loc[(pred.gene_id == gene) & (pred.group == label)].sort_values('Pseudotime')
                if p.Pseudotime.duplicated().any():
                    raise ValueError('duplicate gene/branch/pseudotime predictions')
                y = np.asarray(p.fitted_mean, float)
                if np.any(y < 0) or np.isinf(y).any():
                    raise ValueError('fitted means must be nonnegative finite or NA')
                if len(p) >= 2:
                    matrix[i] = np.interp(t, p.Pseudotime, y, left=np.nan, right=np.nan)
            else:
                fit = d['models'][gene]['full']
                gene_obs = obs.loc[obs.gene_id == gene, 'response']
                if len(gene_obs) and np.all(gene_obs == 0):
                    matrix[i] = 0.
                elif G is not None and fit is not None and fit['converged']:
                    with np.errstate(over='ignore', under='ignore'):
                        matrix[i] = np.exp(G @ fit['coefficients'])
                    if not np.isfinite(matrix[i]).all():
                        matrix[i] = np.nan
                        reasons[gene] = 'nonfinite_prediction'
                else:
                    reasons[gene] = 'fit_unavailable'
        values.append(pd.DataFrame(matrix, index=pd.Index(genes, name='gene_id'), columns=t))
    diagnostics = dict(mode=mode, branches=labels, observed_coverage=coverage,
                       prediction_range=[float(t[0]), float(t[-1])],
                       extrapolated_ranges=[dict(branch=label, below=bool(t[0] < c[0]),
                                                 above=bool(t[-1] > c[1]))
                                            for label, c in zip(labels, coverage)],
                       prediction='frozen NB log-link' if not is_long else 'piecewise-linear long-table interpolation',
                       failed_genes=reasons, significance=False)
    return values[0], values[1], diagnostics


@single_threaded
def calculate_monocle2_abcs(source, *, n_grid_points=5000, grid=None, mode='observed',
                            branches=None, dispersion_function=None):
    """Signed A-minus-B trapezoid integral, round(3); also named absolute area.

    observed integrates real PT units on common coverage. reference predicts
    0..max(PT) with natural linear extrapolation and uses the R hardcoded total
    integration width 100 (equivalent to R on its uniform grid). The unrounded
    signed integral and PT-unit integral are retained. No automatic gene filter.

    Parameters
    ----------
    source : required
        ``run_monocle2_branch_test`` result (uses ``attrs['beam_details']``), the details dict, a
        branch dataset (refitted with ``dispersion_function``), or a long prediction table with
        ``gene_id``, ``group``, ``Pseudotime``, ``fitted_mean`` (interpolated; ``'observed'``
        only). Exactly two branches required.
    n_grid_points : default 5000
        Number of evenly spaced grid points (integer >= 2) when ``grid`` is ``None``.
    grid : default None
        Explicit strictly increasing finite pseudotime grid (at least two points) inside the
        permitted range.
    mode : default 'observed'
        ``'observed'`` or ``'reference'`` (see above; requires fitted models).
    branches : default None
        Order of the two existing branch labels ``[A, B]``; ``None`` uses the fitted level order.
    dispersion_function : default None
        Needed only when ``source`` is a branch dataset, to run ``run_monocle2_branch_test``.

    Returns
    -------
    DataFrame indexed by ``gene_id`` with ``signed_abc``, ``signed_abc_unrounded``,
    ``absolute_abc``, ``signed_abc_pt_units``, ``branch_a``, ``branch_b``; diagnostics in
    ``.attrs['diagnostics']``.

    Examples
    --------
    >>> from sctidy.trajectory.monocle2_branch_metrics import calculate_monocle2_abcs
    >>> abcs = calculate_monocle2_abcs(beam_result, n_grid_points=5000)
    """
    a, b, diag = _curves(source, num=n_grid_points, grid=grid, mode=mode, branches=branches,
                         dispersion_function=dispersion_function)
    t = a.columns.to_numpy(float)
    delta = a.to_numpy()-b.to_numpy()
    dx = np.diff(t)
    real = np.sum((delta[:, :-1]+delta[:, 1:])*.5*dx, axis=1)
    width = 100/(t[-1]-t[0]) if mode == 'reference' else 1.
    signed = real*width
    absolute = np.sum((np.abs(delta[:, :-1])+np.abs(delta[:, 1:]))*.5*dx, axis=1)*width
    out = pd.DataFrame(dict(signed_abc=np.round(signed, 3), signed_abc_unrounded=signed,
                            absolute_abc=absolute, signed_abc_pt_units=real), index=a.index)
    out['branch_a'], out['branch_b'] = diag['branches']
    diag['integration'] = 'hardcoded width 100' if mode == 'reference' else 'actual pseudotime spacing'
    diag['absolute_area'] = 'trapezoid of sampled absolute differences; not R calABCs'
    out.attrs['diagnostics'] = diag
    return out


def _row_normalize(frame):
    x = frame.to_numpy()
    finite = np.isfinite(x)
    maxima = np.max(np.where(finite, np.abs(x), -np.inf), axis=1)
    denom = np.where((maxima > 0) & np.isfinite(maxima), maxima, np.nan)
    return pd.DataFrame(x/denom[:, None], index=frame.index, columns=frame.columns)


def _ancestor_anchor(source):
    if not isinstance(source, dict) or 'topology' not in source:
        raise ValueError('after_bifurcation requires explicit ancestor_anchor or branch dataset')
    m = source['metadata']
    common = source['topology']['common_ancestor_cells']
    return float(m.loc[m.original_cell_id.isin(common), 'beam_pseudotime'].max())


@sctidy_io
@single_threaded
def calculate_monocle2_ilrs(source, *, n_grid_points=100, grid=None, limit=3.,
                           mode='observed', branches=None, output_type='all',
                           ancestor_anchor=None, dispersion_function=None):
    """Return raw/clipped ILR, branch curves, divergence and normalized matrices.

    Raw ILR=log2((A+1)/(B+1)). Source normalization intentionally uses the
    row maximum of abs(log2((A+.1)/(B+.1))) for the *clipped* ILR numerator.
    Zero/allmissing denominators yield NA, never false zero. No VST support.
    after_bifurcation selects actual grid PT >= ancestor_anchor, not columns.

    Parameters
    ----------
    source : required
        Fitted BEAM source, as in ``calculate_monocle2_abcs``.
    n_grid_points : default 100
        Number of evenly spaced grid points (integer >= 2) when ``grid`` is ``None``.
    grid : default None
        Explicit strictly increasing finite pseudotime grid.
    limit : default 3.0
        Positive clipping limit for the clipped ILR.
    mode : default 'observed'
        ``'observed'`` or ``'reference'``, as in ``calculate_monocle2_abcs``.
    branches : default None
        Order of the two branch labels.
    output_type : default 'all'
        ``'all'`` or ``'after_bifurcation'`` (keep only grid times >= the ancestor anchor).
    ancestor_anchor : default None
        Pseudotime anchor for ``'after_bifurcation'``; ``None`` takes the maximum
        ``beam_pseudotime`` of common-ancestor cells, which requires ``source`` to be a branch
        dataset.
    dispersion_function : default None
        Needed only when ``source`` is a branch dataset.

    Returns
    -------
    dict with ``raw_ilr``, ``clipped_ilr``, ``branch_a``, ``branch_b``, ``raw_divergence``,
    ``normalized_divergence``, ``normalized_ilr`` (genes x grid DataFrames) and ``diagnostics``.

    Examples
    --------
    >>> from sctidy.trajectory.monocle2_branch_metrics import calculate_monocle2_ilrs
    >>> ilrs = calculate_monocle2_ilrs(beam_result, limit=3.0)
    """
    limit = _number(limit, 'limit')
    if limit <= 0:
        raise ValueError('limit must be positive')
    if output_type not in ('all', 'after_bifurcation'):
        raise ValueError('output_type must be all or after_bifurcation')
    a, b, diag = _curves(source, num=n_grid_points, grid=grid, mode=mode, branches=branches,
                         dispersion_function=dispersion_function)
    if output_type == 'after_bifurcation':
        anchor = _ancestor_anchor(source) if ancestor_anchor is None else _number(ancestor_anchor, 'ancestor_anchor')
        keep = a.columns.to_numpy(float) >= anchor
        if not keep.any():
            raise ValueError('no grid times at/after ancestor anchor')
        a, b = a.loc[:, keep], b.loc[:, keep]
        diag.update(ancestor_anchor=anchor, after_bifurcation='actual PT >= ancestor anchor; source indexing bug corrected')
    raw = np.log2((a+1)/(b+1))
    clipped = raw.clip(-limit, limit)
    divergence = a-b
    normalization = np.log2((a+.1)/(b+.1))
    norm_denom = normalization.abs().max(axis=1).replace(0, np.nan)
    diag.update(limit=limit, vst='not implemented', output_type=output_type,
                normalization='source .1 denominator for clipped ILR; zero denominator -> NA')
    return dict(raw_ilr=raw, clipped_ilr=clipped, branch_a=a, branch_b=b,
                raw_divergence=divergence, normalized_divergence=_row_normalize(divergence),
                normalized_ilr=clipped.div(norm_denom, axis=0), diagnostics=diag)


@single_threaded
def detect_monocle2_bifurcation_points(ilrs, *, threshold=.1, detect_all=True,
                                      return_cross_point=True, ancestor_anchor=None):
    """Peak/last-prepeak-zero-interval algorithm, returning actual unsigned PT + direction.

    Input is a gene x real-PT DataFrame or calculate_monocle2_ilrs dict (clipped).
    Zero crossing time is the LEFT grid endpoint of x[i]*x[i+1]<=0, as in R;
    not interpolated. First tied absolute maximum wins. Threshold search is only
    from that crossing through the peak, with strict abs(ILR)>threshold. No
    prepeak crossing -> unavailable (source's vacuous-all case). Partial NA ->
    unavailable rather than guessing across missing intervals. R signed column
    indices are returned separately; time=0 is valid and never encodes direction.

    Parameters
    ----------
    ilrs : required
        Genes x pseudotime DataFrame (strictly increasing numeric columns) or a
        ``calculate_monocle2_ilrs`` result (its ``clipped_ilr`` is used).
    threshold : default 0.1
        Non-negative threshold; with ``return_cross_point=False``, the first point from the
        crossing to the peak with ``abs(ILR) > threshold`` is chosen.
    detect_all : default True
        Boolean; with ``return_cross_point=False``, if no point reaches the threshold, fall back to
        the segment's maximum (reason ``below_threshold_peak_fallback``) instead of NA.
    return_cross_point : default True
        Boolean; if true, return the zero-crossing time itself; otherwise apply the threshold
        search.
    ancestor_anchor : default None
        Optional pseudotime; only grid columns >= this value are searched.

    Returns
    -------
    DataFrame indexed by ``gene_id`` with ``Pseudotime``, ``direction``, ``peak_time``,
    ``cross_time``, ``signed_source_index``, ``tied_peak``, ``reason``; diagnostics in
    ``.attrs['diagnostics']``.

    Examples
    --------
    >>> from sctidy.trajectory.monocle2_branch_metrics import detect_monocle2_bifurcation_points
    >>> bifurcation_points = detect_monocle2_bifurcation_points(ilrs, threshold=0.1)
    """
    threshold = _number(threshold, 'threshold')
    detect_all = _flag(detect_all, 'detect_all')
    return_cross_point = _flag(return_cross_point, 'return_cross_point')
    m = ilrs['clipped_ilr'] if isinstance(ilrs, dict) else ilrs
    if not isinstance(m, pd.DataFrame) or not m.index.is_unique:
        raise ValueError('ILRs must be a gene-indexed matrix with unique IDs')
    t = np.asarray(m.columns)
    if t.dtype.kind not in 'iuf' or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError('ILR columns must be strictly increasing finite numeric pseudotimes')
    positions = np.arange(len(t))
    if ancestor_anchor is not None:
        anchor = _number(ancestor_anchor, 'ancestor_anchor')
        keep = t >= anchor
        m, t, positions = m.loc[:, keep], t[keep], positions[keep]
    rows = []
    for gene, series in m.iterrows():
        x = series.to_numpy(dtype=float)
        row = dict(gene_id=gene, Pseudotime=np.nan, direction=np.nan, peak_time=np.nan,
                   cross_time=np.nan, signed_source_index=np.nan, tied_peak=False, reason=None)
        if len(x) < 2:
            row['reason'] = 'insufficient_grid'
        elif not np.isfinite(x).all():
            row['reason'] = 'all_missing' if np.isnan(x).all() else 'nonfinite_ilr'
        else:
            peaks = np.flatnonzero(np.abs(x) == np.max(np.abs(x)))
            peak = int(peaks[0])
            row.update(peak_time=float(t[peak]), tied_peak=len(peaks) > 1)
            crossings = np.flatnonzero(x[:-1]*x[1:] <= 0)
            crossings = crossings[crossings < peak]
            if not len(crossings):
                row['reason'] = 'no_prepeak_zero_crossing'
            else:
                cross = int(crossings[-1])
                row['cross_time'] = float(t[cross])
                chosen = cross
                direction = np.sign(x.sum())
                if not return_cross_point:
                    segment = x[cross:peak+1]
                    direction = np.sign(segment.sum())
                    hits = np.flatnonzero(np.abs(segment) > threshold)
                    if len(hits):
                        chosen = cross+int(hits[0])
                    elif detect_all and not np.any(np.abs(segment) >= threshold):
                        chosen = cross+int(np.argmax(np.abs(segment)))
                        row['reason'] = 'below_threshold_peak_fallback'
                    else:
                        chosen = None
                        row['reason'] = 'threshold_equal_only' if np.any(np.abs(segment) == threshold) else 'threshold_not_exceeded'
                row['direction'] = direction
                if chosen is not None:
                    row.update(Pseudotime=float(t[chosen]),
                               signed_source_index=float((positions[chosen]+1)*direction))
        rows.append(row)
    out = pd.DataFrame(rows).set_index('gene_id') if rows else pd.DataFrame(
        columns=['Pseudotime', 'direction', 'peak_time', 'cross_time', 'signed_source_index', 'tied_peak', 'reason'],
        index=pd.Index([], name='gene_id'))
    out.attrs['diagnostics'] = dict(threshold=threshold, detect_all=detect_all,
        return_cross_point=return_cross_point, time_units='actual grid pseudotime',
        partial_na='unavailable', equal_threshold='NA instead of source -Inf empty max defect',
        significance=False)
    return out
