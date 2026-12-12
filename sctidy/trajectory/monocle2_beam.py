"""Monocle2 BEAM branch construction and fixed-size NB spline LRT.

Independent mathematical rewrite of monocle-release R/BEAM.R (Artistic-2.0).
No trajectory fitting, root replacement, R runtime, saving, or sample-level claims.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse

from sctidy.trajectory.monocle2_preprocessing import _ids, _flag, _integer, _number
from sctidy.trajectory.monocle2_smooth import _inputs, compare_monocle2_smooth_groups
from sctidy.core._threads import single_threaded
from sctidy.core._boundary import sctidy_io

__all__ = ['build_monocle2_branch_dataset', 'run_monocle2_branch_test',
           'identify_monocle2_branch_genes']


def _pair(values, name):
    if isinstance(values, (str, bytes)) or values is None:
        raise ValueError(f'{name} requires two distinct values')
    values = list(values)
    if len(values) != 2 or any(pd.isna(x) for x in values) or values[0] == values[1]:
        raise ValueError(f'{name} requires two distinct nonmissing values')
    return values


def _topology(trajectory, meta):
    nodes, edges, proj = (trajectory[k] for k in ('nodes', 'edges', 'projections'))
    ids = _ids(nodes.index, 'principal node IDs')
    if not isinstance(edges, pd.DataFrame) or not {'source', 'target'} <= set(edges):
        raise ValueError('principal edges require source/target')
    adj = {v: [] for v in ids}
    for a, b in edges[['source', 'target']].itertuples(index=False, name=None):
        if a not in adj or b not in adj or a == b or b in adj[a]:
            raise ValueError('invalid principal tree edge')
        adj[a].append(b)
        adj[b].append(a)
    root = trajectory['trajectory_graph']['principal_root']
    if root not in adj:
        raise ValueError('unknown principal root')
    parent, order = {root: None}, [root]
    for v in order:
        for w in adj[v]:
            if w == parent[v]:
                continue
            if w in parent:
                raise ValueError('principal tree contains a cycle')
            parent[w] = v
            order.append(w)
    if len(parent) != len(ids) or len(edges) != len(ids)-1:
        raise ValueError('principal tree must be connected')
    if not isinstance(proj, pd.DataFrame) or set(_ids(proj.index, 'projection IDs')) != set(meta.index):
        raise ValueError('projection barcodes must match counts')
    near = proj.loc[meta.index, 'nearest_vertex'].copy()
    if near.isna().any() or not near.isin(ids).all():
        raise ValueError('invalid nearest principal vertex')
    cell_root = trajectory['trajectory_graph']['cell_root']
    if cell_root not in meta.index or 'State' not in meta or meta.State.isna().any():
        raise ValueError('trajectory needs valid cell root and nonmissing State')
    # R BEAM chooses the first degree-one vertex mapped by cells in root State.
    # Do not silently replace an explicitly established trajectory root.
    candidates = [v for v in near[meta.State == meta.loc[cell_root, 'State']] if len(adj[v]) == 1]
    if not candidates or candidates[0] != root or len(adj[root]) != 1:
        raise ValueError('source root-State leaf disagrees with trajectory root; no rerooting performed')
    table = pd.DataFrame({'ordinal': np.arange(1, 1+sum(len(adj[v]) > 2 for v in ids)),
                          'node_id': [v for v in ids if len(adj[v]) > 2]})
    return adj, parent, near, root, table


@sctidy_io
@single_threaded
def build_monocle2_branch_dataset(trajectory, counts=None, *, size_factors=None,
                                   gene_ids=None, cell_ids=None, branch_point=None,
                                   branch_states=None, branch_labels=None,
                                   progenitor_method='duplicate', stretch=True,
                                   count_mode='integer'):
    """Build a native named dict using nearest-principal-vertex source membership.

    trajectory is an order_monocle2_cells/fit_monocle2_trajectory result. The
    runner supplies counts/IDs/size_factors through preprocessing by default.
    All supplied genes (including undetected genes) are retained, in input order.
    Select either branch_point (local 1-based ordinal OR explicit node ID), or
    branch_states (two terminal States); omission selects ordinal 1. No implicit
    priority: specifying both is an error. See topology.branch_points for mapping.
    duplicate copies every ancestor once per path, at unit weight. sequential_split
    alternates PT-sorted ancestors and additionally copies the minimum-PT ancestor
    into branch 2. Generated metadata collisions are renamed, never overwritten.
    Original pseudotime and State stay intact; beam_pseudotime is the model time.

    Parameters
    ----------
    trajectory : required
        ``order_monocle2_cells`` or ``fit_monocle2_trajectory`` result (needs ``cells`` with
        ``Pseudotime`` and ``State``, ``nodes``, ``edges``, ``projections``, ``trajectory_graph``).
    counts : default None
        Raw genes x cells counts (DataFrame or sparse with IDs). ``None`` uses
        ``trajectory['preprocessing']['counts']`` (filtered counts from the runner).
    size_factors : default None
        Positive barcode-indexed Series; ``None`` uses the trajectory's size factors.
    gene_ids : default None
        Gene IDs for sparse counts; defaults to the preprocessing IDs when counts come from the
        trajectory.
    cell_ids : default None
        Cell IDs for sparse counts; defaults as for ``gene_ids``.
    branch_point : default None
        Branch node as a 1-based ordinal among branch nodes (see ``topology['branch_points']``) or
        an explicit node ID such as ``'Y_3'``; ``None`` (with no ``branch_states``) means ordinal
        1. The node must have exactly two downstream components.
    branch_states : default None
        Two States mapping to downstream terminal leaves; their common bifurcation is used.
        Mutually exclusive with ``branch_point``.
    branch_labels : default None
        Two distinct non-empty strings naming the branches; ``None`` uses the child node IDs (or
        the State values).
    progenitor_method : default 'duplicate'
        ``'duplicate'`` (copy every common-ancestor cell once per branch) or ``'sequential_split'``
        (alternate pseudotime-sorted ancestors between branches and copy the minimum-pseudotime
        ancestor into branch 2).
    stretch : default True
        Boolean; if true, rescale each branch's downstream pseudotime to the longer branch and then
        to a maximum of 100.
    count_mode : default 'integer'
        ``'integer'`` or ``'rounded_reference'`` (non-integer counts accepted).

    Returns
    -------
    dict with ``counts`` (CSR, genes x branch cells), ``metadata`` (adds ``original_cell_id``,
    ``beam_pseudotime``, ``Branch``, ``beam_weight``), ``gene_ids``, ``cell_ids``,
    ``size_factors``, ``original_cell_mapping``, ``topology``, ``parameters`` and ``diagnostics``.

    Examples
    --------
    >>> from sctidy.trajectory.monocle2_beam import build_monocle2_branch_dataset
    >>> branch_dataset = build_monocle2_branch_dataset(trajectory, branch_point=1, branch_labels=['Cell fate 1', 'Cell fate 2'])
    """
    if not isinstance(trajectory, dict) or not {'cells', 'nodes', 'edges', 'projections', 'trajectory_graph'} <= trajectory.keys():
        raise ValueError('trajectory must be an existing native ordering/runner result')
    if branch_states is not None and branch_point is not None:
        raise ValueError('branch_point and branch_states are mutually exclusive')
    if progenitor_method not in ('duplicate', 'sequential_split'):
        raise ValueError('progenitor_method must be duplicate or sequential_split')
    stretch = _flag(stretch, 'stretch')
    prepared = trajectory.get('preprocessing', {})
    if counts is None:
        if 'counts' not in prepared:
            raise ValueError('counts required for ordering-only trajectory')
        counts = prepared['counts']
        if isinstance(counts, np.ndarray):
            counts = pd.DataFrame(counts.copy(), index=prepared['gene_ids'], columns=prepared['cell_ids'])
        if not isinstance(counts, pd.DataFrame):
            gene_ids = prepared['gene_ids'] if gene_ids is None else gene_ids
            cell_ids = prepared['cell_ids'] if cell_ids is None else cell_ids
    if size_factors is None:
        size_factors = trajectory.get('size_factors', prepared.get('size_factors'))
    raw, genes, cells, meta, pt, sf, _ = _inputs(
        counts, trajectory['cells'], size_factors, lambda m: 1., gene_ids, cell_ids,
        'Pseudotime', True, count_mode)
    if np.any(pt < 0):
        raise ValueError('pseudotime must be nonnegative')
    adj, parent, near, root, table = _topology(trajectory, meta)

    def path(v):
        result = []
        while v is not None:
            result.append(v)
            v = parent[v]
        return list(reversed(result))

    if branch_states is not None:
        states = _pair(branch_states, 'branch_states')
        node_paths, tips = [], []
        for state in states:
            mask = meta.State == state
            if not mask.any():
                raise ValueError('unknown branch_states')
            leaves = [v for v in near[mask] if len(adj[v]) == 1 and v != root]
            if not leaves:
                raise ValueError('branch_states must map to downstream terminal leaves')
            tip = leaves[0]  # Source first leaf in original cell order, not max PT.
            tips.append(tip)
            node_paths.append(path(tip))
        common_nodes = [a for a, b in zip(*node_paths) if a == b]
        junction = common_nodes[-1]
        if tips[0] == tips[1] or junction in tips or len(adj[junction]) != 3:
            raise ValueError('states do not define a binary common bifurcation')
        path_nodes = [set(p) for p in node_paths]
        path_keys = [str(s) for s in states]
    else:
        branch_point = 1 if branch_point is None else branch_point
        if isinstance(branch_point, str):
            junction = branch_point
            if junction not in set(table.node_id):
                raise ValueError('branch_point node ID is not a branch node')
        else:
            ordinal = _integer(branch_point, 'branch_point', 1)
            if ordinal > len(table):
                raise ValueError('branch_point ordinal is unavailable (linear tree has no branch)')
            junction = table.iloc[ordinal-1].node_id
        if len(adj[junction]) != 3 or junction == root:
            raise ValueError('branch point must have exactly two downstream components; trifurcation unsupported')
        common_nodes = path(junction)
        path_nodes, path_keys = [], []
        # Preserve principal vertex index order, as igraph neighbor enumeration.
        node_order = list(adj)
        for child in sorted((v for v in adj[junction] if v != parent[junction]), key=node_order.index):
            component, queue = set(), [child]
            for v in queue:
                component.add(v)
                queue.extend(w for w in adj[v] if w != junction and w not in component and w not in queue)
            path_nodes.append(set(common_nodes) | component)
            path_keys.append(child)
        tips = None
        states = None
    labels = path_keys if branch_labels is None else _pair(branch_labels, 'branch_labels')
    if any(not isinstance(x, str) or not x for x in labels) or len(set(labels)) != 2:
        raise ValueError('branch_labels must be two distinct nonempty strings')
    paths = [np.flatnonzero(near.isin(p).to_numpy()) for p in path_nodes]
    common = np.array([i for i in paths[0] if i in set(paths[1])], dtype=int)
    if len(common) == 0:
        raise ValueError('no common ancestor cells')
    distal = [np.array([i for i in p if i not in set(common)], dtype=int) for p in paths]
    if any(len(p) == 0 for p in distal):
        raise ValueError('each branch requires downstream cells')
    selected = np.array(list(dict.fromkeys(np.r_[paths[0], paths[1]])), dtype=int)
    model_pt = pt.copy()
    anchor = float(pt[common].max())
    maxima = [float(pt[p].max()) for p in paths]
    if any(m <= anchor for m in maxima):
        raise ValueError('zero downstream pseudotime coverage relative to ancestor anchor')
    if stretch:
        maximum = max(maxima)
        for d, m in zip(distal, maxima):
            model_pt[d] = (pt[d]-anchor)*(maximum-anchor)/(m-anchor)+anchor
        model_pt[selected] *= 100/maximum  # Source does NOT subtract the root PT.
    if not np.isfinite(model_pt[selected]).all():
        raise ValueError('nonfinite stretched pseudotime')
    indices, new_ids, codes = [], [], []
    occupied = set(cells)

    def generated(name):
        while name in occupied:
            name = '_' + name
        occupied.add(name)
        return name

    if progenitor_method == 'duplicate':
        for j in range(2):
            indices.extend(common)
            new_ids.extend(generated(f'duplicate_{j+1}_{k+1}') for k in range(len(common)))
            indices.extend(distal[j])
            new_ids.extend(cells[distal[j]])
            codes.extend([j]*(len(common)+len(distal[j])))
    else:
        indices = selected.tolist()
        new_ids = cells[selected].tolist()
        assignments = {i: j for j in range(2) for i in distal[j]}
        ordered = common[np.argsort(pt[common], kind='stable')]
        assignments.update({i: k % 2 for k, i in enumerate(ordered)})
        codes = [assignments[i] for i in selected] + [1]
        indices.append(int(ordered[0]))
        new_ids.append(generated('duplicate_root'))
    indices = np.array(indices, dtype=int)
    out_meta = meta.iloc[indices].copy(deep=True)
    out_meta.index = pd.Index(new_ids, name='cell_id')
    generated_columns = {'original_cell_id': cells[indices].to_numpy(),
                         'beam_pseudotime': model_pt[indices],
                         'Branch': pd.Categorical([labels[j] for j in codes], categories=labels),
                         'beam_weight': np.ones(len(indices))}
    renames = {}
    for column in generated_columns:
        if column in out_meta:
            name = 'metadata:' + column
            while name in out_meta or name in generated_columns:
                name = 'metadata:' + name
            out_meta.rename(columns={column: name}, inplace=True)
            renames[column] = name
    for column, values in generated_columns.items():
        out_meta[column] = values
    out_counts = sparse.csr_matrix(raw)[:, indices].copy()
    return dict(counts=out_counts, metadata=out_meta, gene_ids=genes.copy(),
                cell_ids=pd.Index(new_ids), size_factors=pd.Series(sf[indices], index=new_ids, name='Size_Factor'),
                original_cell_mapping=pd.Series(cells[indices].to_numpy(), index=new_ids, name='original_cell_id'),
                topology=dict(branch_points=table, branch_node=junction, principal_root=root,
                              common_nodes=list(common_nodes), common_ancestor_cells=cells[common].tolist(),
                              paths={label: cells[p].tolist() for label, p in zip(labels, paths)},
                              path_nodes={label: [v for v in adj if v in p] for label, p in zip(labels, path_nodes)},
                              terminal_nodes=tips),
                parameters=dict(progenitor_method=progenitor_method, stretch=stretch,
                                branch_point=branch_point, branch_states=states,
                                branch_labels=list(labels), count_mode=count_mode,
                                anchor=anchor, path_maxima=maxima, root_policy='require_source_root_State_leaf_match'),
                diagnostics=dict(metadata_renames=renames, weights='unit; not biological replicates',
                                 gene_scope='all supplied genes; no detection filtering',
                                 membership='nearest principal vertex; no cell_tree shortcut',
                                 source='monocle-release R/BEAM.R; independent mathematical rewrite; Artistic-2.0'))


@single_threaded
def run_monocle2_branch_test(branch_dataset, *, dispersion_function, df=3,
                         grid_points=80, max_iter=100, tol=1e-9):
    """Return ALL-gene DataFrame; details/predictions in attrs['beam_details'].

    First call build_monocle2_branch_dataset explicitly. Tests Branch main effect
    AND spline interaction, not interaction only. Hints are recomputed from each
    duplicated gene's mean(round(raw)); response=round(raw/size_factor). Failures
    remain NA with reason. BH precedes significance filtering. No files written.

    Parameters
    ----------
    branch_dataset : required
        Result of ``build_monocle2_branch_dataset``.
    dispersion_function : required
        Required keyword. Callable mapping ``mean(round(raw))`` to dispersion alpha (> 0).
    df : default 3
        Natural-spline degrees of freedom (integer >= 1).
    grid_points : default 80
        Number of evenly spaced pseudotime points (integer >= 2) per branch for the fitted-mean
        predictions.
    max_iter : default 100
        Maximum Newton iterations per NB fit.
    tol : default 1e-09
        Positive convergence tolerance.

    Returns
    -------
    DataFrame indexed by ``gene_id`` (all genes) with ``mean``, ``raw_rounded_mean``,
    ``dispersion``, ``size``, ``LR``, ``df``, ``p_value``, ``fdr``, ``reason``, convergence and
    log-likelihood columns; ``attrs['beam_details']`` holds ``predictions``, ``observations``,
    ``models``, ``basis``, ``design``, ``parameters`` and ``diagnostics``.

    Examples
    --------
    >>> from sctidy.trajectory.monocle2_beam import run_monocle2_branch_test
    >>> beam_result = run_monocle2_branch_test(branch_dataset, dispersion_function=dispersion_function)
    """
    d = branch_dataset
    result = compare_monocle2_smooth_groups(
        d['counts'], d['metadata'], size_factors=d['size_factors'],
        dispersion_function=dispersion_function, gene_ids=d['gene_ids'],
        cell_ids=d['cell_ids'], groupby='Branch', pseudotime_column='beam_pseudotime',
        test='overall', df=df, grid_points=grid_points, max_iter=max_iter, tol=tol,
        count_mode=d['parameters']['count_mode'])
    result['parameters'].update(full_model=f'~sm.ns(PT,df={df})*Branch',
                                reduced_model=f'~sm.ns(PT,df={df})')
    result['diagnostics'].update(beam=True, biological_replicates=False,
                                 construction=d['parameters'].copy())
    table = result.pop('statistics')
    table.attrs['beam_details'] = result
    return table



@single_threaded
def identify_monocle2_branch_genes(trajectory, counts=None, *, state_values,
                                   dispersion_function, size_factors=None,
                                   gene_ids=None, cell_ids=None, branch_point=1,
                                   fold_change_cutoff=1.5, adjusted_p_value_cutoff=0.01,
                                   pseudocount=0.1, group_names=None, count_mode='integer',
                                   genes=None, state_column='State',
                                   gene_detection_minimum_expression=0.2):
    """R ``identify_monocle2_branch_genes``: original-State means/FC with duplicate-BEAM q.

    state_values select ONLY the original-cell descriptive means (R
    ``as.character`` match on ``state_column``); branch_point selects the BEAM
    topology independently, as in the R wrapper. ``genes`` (R ``gene_ids``:
    unique, present, request order) restricts the branch test, so BH covers
    exactly those genes and rows follow that order; None tests every gene.
    ``gene_detection_minimum_expression`` is validated only: R ``detectGenes``
    annotates, it does not subset. Failed fits get fdr = 1 as in R
    (``attrs['failed_genes']``/``failure_reasons``).

    Parameters
    ----------
    trajectory : required
        Native Monocle 2 trajectory result, as for ``build_monocle2_branch_dataset``.
    counts : default None
        Raw counts; ``None`` uses the trajectory preprocessing counts.
    state_values : required
        Required keyword. Two different State values whose cells define the means (R
        ``as.character`` match).
    dispersion_function : required
        Required keyword. Callable mapping raw rounded mean to dispersion alpha.
    size_factors : default None
        Positive barcode-indexed Series; ``None`` uses the trajectory's size factors.
    gene_ids : default None
        Gene IDs for sparse counts.
    cell_ids : default None
        Cell IDs for sparse counts.
    branch_point : default 1
        Branch point for the BEAM test (ordinal or node ID, as in
        ``build_monocle2_branch_dataset``).
    fold_change_cutoff : default 1.5
        Fold change (>= 1); significant genes need ``abs(log2_fc) > log2(threshold)``.
    adjusted_p_value_cutoff : default 0.01
        Significance cutoff in (0, 1].
    pseudocount : default 0.1
        Pseudocount added to both means in ``log2_fc``.
    group_names : default None
        Two different names for the State groups; ``None`` uses ``State_<s>``.
    count_mode : default 'integer'
        ``'integer'`` or ``'rounded_reference'``.
    genes : default None
        Gene IDs to test (absent dropped, duplicates removed, request order); BH covers exactly
        these genes. ``None`` tests all genes.
    state_column : default 'State'
        Column of ``trajectory['cells']`` holding States for the means.
    gene_detection_minimum_expression : default 0.2
        Validated as a number only; it does not affect the result.

    Returns
    -------
    DataFrame indexed by gene with ``gene``, ``mean_group1``, ``mean_group2``, ``log2_fc``,
    ``fdr``, ``preferred_group``, ``significant``, ``color_group``; provenance, ``failed_genes``
    and ``failure_reasons`` in ``.attrs``.

    Examples
    --------
    >>> from sctidy.trajectory.monocle2_beam import identify_monocle2_branch_genes
    >>> branch_genes = identify_monocle2_branch_genes(trajectory, state_values=['2', '3'], dispersion_function=dispersion_function, branch_point=1)
    """
    from sctidy.trajectory.monocle2_differential import (
        _classify,
        _group_names,
        _match_metadata_value,
        _r_character,
        _resolve_genes,
        _thresholds,
        _two_values,
    )
    states = _two_values(state_values, 'state_values')
    fc, cutoff, pc = _thresholds(fold_change_cutoff, adjusted_p_value_cutoff, pseudocount)
    _number(gene_detection_minimum_expression, 'gene_detection_minimum_expression')
    if _r_character(states[0]) == _r_character(states[1]):
        raise ValueError('state_values must contain two different states.')
    if group_names is None:
        names = [f'State_{_r_character(s)}' for s in states]
    else:
        if isinstance(group_names, (str, bytes)) or len(list(group_names)) != 2:
            raise ValueError('group_names must contain two names')
        names = list(group_names)
    g1, g2 = _group_names(*names)
    if not isinstance(state_column, str) or not state_column or state_column not in trajectory['cells']:
        raise ValueError(f'state_column not found in trajectory cells: {state_column}')
    d = build_monocle2_branch_dataset(
        trajectory, counts, size_factors=size_factors, gene_ids=gene_ids, cell_ids=cell_ids,
        branch_point=branch_point, progenitor_method='duplicate', count_mode=count_mode)
    selected = _resolve_genes(genes, d['gene_ids'])
    # Read untouched original data, never means of the duplicated branch dataset.
    prepared = trajectory.get('preprocessing', {})
    original = prepared.get('counts') if counts is None else counts
    sf = size_factors if size_factors is not None else trajectory.get('size_factors', prepared.get('size_factors'))
    gids = prepared.get('gene_ids') if counts is None else gene_ids
    cids = prepared.get('cell_ids') if counts is None else cell_ids
    if isinstance(original, np.ndarray) and counts is None:
        original = pd.DataFrame(original.copy(), index=gids, columns=cids)
    if isinstance(original, pd.DataFrame):
        gids = cids = None
    raw, all_genes, cells, meta, _, factors, _ = _inputs(
        original, trajectory['cells'], sf, dispersion_function, gids, cids,
        'Pseudotime', True, count_mode)
    masks = [_match_metadata_value(meta[state_column], s) for s in states]
    if not masks[0].any() or not masks[1].any():
        raise ValueError('No cells were found for one or both requested states.')
    if len(selected) != len(d['gene_ids']):
        # R branchTest(cds[gene_ids, ]): only the requested rows enter the test.
        rows = d['gene_ids'].get_indexer(selected)
        d = dict(d, counts=d['counts'][rows], gene_ids=pd.Index(selected))
    stats = run_monocle2_branch_test(d, dispersion_function=dispersion_function)
    rows = all_genes.get_indexer(selected)
    means = []
    for mask in masks:
        x = sparse.csr_matrix(raw)[rows][:, mask].multiply(1/factors[mask])
        means.append(np.asarray(x.mean(axis=1)).ravel())
    with np.errstate(divide='ignore', invalid='ignore'):
        logfc = np.log2((means[0]+pc)/(means[1]+pc))
    ok = stats.p_value.loc[selected].notna().to_numpy()
    # R differentialGeneTest: FAIL rows carry qval = 1 (here fdr = 1), outside the BH set.
    out = pd.DataFrame(dict(gene=selected, mean_group1=means[0], mean_group2=means[1],
                            log2_fc=logfc, fdr=np.where(ok, stats.fdr.loc[selected].to_numpy(), 1.)),
                       index=pd.Index(selected))
    significant, preferred, color = _classify(out, cutoff, fc, g1, g2)
    out['preferred_group'] = preferred
    out['significant'] = significant
    out['color_group'] = color
    out.attrs.update(mean_source='original raw / size_factor, selected State cells, no duplication',
                     fdr_source='duplicate BEAM branch-point full-vs-common spline LRT',
                     gene_scope='requested genes (R gene_ids) or all; undetected genes retained',
                     failed_genes=[g for g, good in zip(selected, ok) if not good],
                     failed_fdr='1 (R differentialGeneTest FAIL convention)',
                     failure_reasons=stats.reason.loc[selected][~ok].to_dict(),
                     pseudocount=pc, state_values=list(states), group_names=[g1, g2],
                     fold_change_cutoff=fc, adjusted_p_value_cutoff=cutoff,
                     log2_fc_direction='group_1_over_group_2',
                     numerical_parity='closed-form/converged NB fit; R monocle stops VGAM at epsilon=0.1')
    return out
