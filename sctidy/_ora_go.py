"""Wang semantic values and clusterProfiler simultaneous GO simplify selection."""
from __future__ import annotations

import numpy as np

_WEIGHT = {'is_a': .8, 'isa': .8, 'is a': .8, 'part_of': .6, 'part of': .6}


def _semantic_values(term, graph):
    # GOSemSim 2.40 getSV takes the FIRST path encountered, not the maximum
    # over paths. Preserve its breadth-first traversal and reference edge order.
    # Relation names are normalized as in getSV: isa / is a -> is_a (0.8),
    # part of -> part_of (0.6), anything else (regulates, ...) -> other (0.7).
    if term == 'all':
        return {'all':1.}
    values = {term:1.}
    frontier = {term}
    steps = 0
    while frontier:
        edges = []
        for child in frontier:
            for edge in graph.get(child, ()):
                parent, relation = edge[:2]
                ordinal = edge[2] if len(edge) > 2 else list(graph).index(child)
                edges.append((ordinal,child,parent,relation))
        if not edges:
            break
        pending = []
        for _, child, parent, relation in sorted(edges):
            weight = _WEIGHT.get(relation, .7)
            pending.append((parent,weight*values[child]))
        for parent, value in pending:
            values.setdefault(parent,value)
        frontier = {parent for parent,_ in pending}
        steps += 1
        if steps > len(graph)+1:
            raise ValueError('GO graph contains a cycle')
    values['all'] = 0.
    return values


def _wang(a,b):
    common = a.keys() & b.keys()
    if not common:
        return np.nan
    return float(np.round(sum(a[t]+b[t] for t in common)/(sum(a.values())+sum(b.values())),3))


def _simplify(frame, graph, cutoff, ancestor_counts=None):
    if frame.empty:
        return frame
    ids = frame.ID.tolist()
    values = {term:_semantic_values(term,graph) for term in ids}
    ancestors = ancestor_counts or {t:len(v)-1 for t,v in values.items()}
    scores = frame.set_index('ID')['adjusted_p_value'].to_dict()
    remove = set()
    # R merge sorts go1 lexically, and ties use first which.max(ancestor count).
    for term in ids:
        near = [other for other in sorted(ids)
                if (1. if term == other else _wang(values[term],values[other])) > cutoff]
        if len(near) < 2:
            continue
        best = min(scores[t] for t in near)
        tied = [t for t in near if scores[t] == best]
        selected = max(tied, key=lambda t:ancestors.get(t,0))
        remove.update(t for t in near if t != selected)
    return frame.loc[~frame.ID.isin(remove)].reset_index(drop=True)
