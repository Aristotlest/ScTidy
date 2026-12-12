"""clusterProfiler 4.22 ORA arithmetic: enrichit 0.2.7 ``ora_gson`` + ``get_enriched``.

``_enrich`` reproduces ``enrichit::ora_gson`` (the engine of ``enrichGO`` and
``enrichKEGG``) followed by the ``as.data.frame`` filter ``get_enriched``:

* query genes are de-duplicated in input order; the background is the annotated
  genes, or their intersection with an explicit universe (then the gene sets are
  intersected with it as well);
* gene sets are visited in sorted ID order (R ``split`` factor levels) and
  size-filtered on their in-background size;
* ``K`` = query genes in the background, ``M`` = set size in the background,
  ``p = phyper(Count - 1, M, N - M, K, lower.tail = FALSE)``; rows are sorted by
  p (stable), rows with ``Count == 0`` are dropped before BH / q-values;
* q-values are ``sctidy._r.qvalue.calculate_qvalue`` (enrichit's qvalue cascade);
* ``get_enriched`` keeps ``pvalue <= cut`` and ``p.adjust <= cut``; the q-value
  cutoff is row-wise and rows whose q-value is NA bypass it, with R's warnings.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.stats import hypergeom

from sctidy._r.qvalue import calculate_qvalue
from sctidy._r.stats import p_adjust
from sctidy._utils.paths import SKIP_PACKAGE_FRAMES

_COLUMNS = ['ID', 'Description', 'GeneRatio', 'BgRatio', 'RichFactor', 'FoldEnrichment',
            'oddsRatio', 'zScore', 'p_value', 'adjusted_p_value', 'q_value', 'geneID', 'Count',
            'SetSize', 'DESize', 'UniverseSize']
# Public boundary: clusterProfiler structural and effect columns -> scTidy snake_case names.
# The port keeps clusterProfiler names; R oracle tests map back before comparing.
PUBLIC_COLUMNS = {'ID': 'term_id', 'Description': 'term_description', 'GeneRatio': 'gene_ratio',
                  'BgRatio': 'bg_ratio', 'RichFactor': 'rich_factor', 'FoldEnrichment': 'fold_enrichment',
                  'oddsRatio': 'odds_ratio', 'zScore': 'z_score', 'geneID': 'genes', 'Count': 'overlap',
                  'SetSize': 'gene_set_size', 'DESize': 'query_size', 'UniverseSize': 'background_size',
                  'ONTOLOGY': 'ontology'}  # overlap/*_size match enrich_gene_sets


def _r_num(x):
    """``as.character`` of a double as used by R ``paste`` (15 significant digits)."""
    return f'{x:.15g}'


def _empty():
    return pd.DataFrame(columns=_COLUMNS)


def _get_enriched(frame, p_cutoff, q_cutoff):
    """enrichit 0.2.7 ``get_enriched`` (the filter behind ``as.data.frame``)."""
    frame = frame.loc[(frame['p_value'] <= p_cutoff).to_numpy()]
    frame = frame.loc[(frame['adjusted_p_value'] <= p_cutoff).to_numpy()]
    if len(frame):
        q = frame['q_value'].to_numpy(dtype=float)
        missing = np.isnan(q)
        if missing.all():
            warnings.warn(f'q_value could not be estimated for any term; q_value_cutoff = '
                          f'{_r_num(q_cutoff)} was not applied. Filter on adjusted_p_value instead.',
                          UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
        else:
            if missing.any():
                warnings.warn(f'q_value is NA for {int(missing.sum())} of {len(frame)} terms; '
                              'those rows bypass q_value_cutoff (their p_value/adjusted_p_value filters '
                              'still apply). Use p_value_cutoff to filter them.',
                              UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
            with np.errstate(invalid='ignore'):
                frame = frame.loc[missing | (q <= q_cutoff)]
    return frame


def _enrich(query, gene_sets, descriptions, universe, min_size, max_size,
            p_cutoff, q_cutoff, p_adjust_method='BH'):
    """One ``enrichGO``/``enrichKEGG`` table; ``p_cutoff=None`` returns the unfiltered result."""
    query = list(dict.fromkeys(str(g) for g in query))
    annotated = set().union(*gene_sets.values()) if gene_sets else set()
    if not any(g in annotated for g in query):           # check_gene_id -> NULL
        return _empty()
    background = annotated
    restricted = False
    if universe is not None:
        background = annotated.intersection(universe)
        restricted = len(background) < len(annotated)
    sets = {term: (members & background if restricted else members)
            for term, members in sorted(gene_sets.items())}
    sets = {term: members for term, members in sets.items() if min_size <= len(members) <= max_size}
    if not sets:                                          # no size-eligible set -> NULL
        return _empty()
    N = len(background)
    K = sum(g in background for g in query)
    rows = []
    for term, members in sets.items():
        hits = [g for g in query if g in members]
        k, M = len(hits), len(members)
        p = float(hypergeom.sf(k - 1, N, M, K))
        rows.append((term, M, k, min(max(p, 0.), 1.), '/'.join(hits)))
    frame = pd.DataFrame(rows, columns=['ID', 'SetSize', 'Count', 'p_value', 'geneID'])
    frame = frame.sort_values('p_value', kind='stable')
    frame = frame.loc[frame['Count'] > 0]                 # zero-overlap rows leave the family
    if frame.empty:
        return _empty()
    k = frame['Count'].to_numpy(dtype=float)
    M = frame['SetSize'].to_numpy(dtype=float)
    n, Nf = float(K), float(N)
    frame['DESize'] = K
    frame['UniverseSize'] = N
    frame['GeneRatio'] = [f'{c}/{K}' for c in frame['Count']]
    frame['BgRatio'] = [f'{s}/{N}' for s in frame['SetSize']]
    with np.errstate(divide='ignore', invalid='ignore'):
        frame['RichFactor'] = k / M
        frame['FoldEnrichment'] = (k / n) / (M / Nf)
        p = frame['p_value'].to_numpy(dtype=float)
        frame['adjusted_p_value'] = p_adjust(p, p_adjust_method)
        frame['q_value'] = calculate_qvalue(p)
        mu = M * n / Nf
        sigma = mu * (Nf - n) * (Nf - M) / Nf / (Nf - 1)
        frame['zScore'] = (k - mu) / np.sqrt(sigma)
        frame['oddsRatio'] = (k * (Nf - M - n + k)) / ((n - k) * (M - k))
    frame['Description'] = [descriptions.get(t, t) for t in frame['ID']]
    frame = frame[_COLUMNS].sort_values('p_value', kind='stable')
    if p_cutoff is not None:
        frame = _get_enriched(frame, p_cutoff, q_cutoff)
    return frame.reset_index(drop=True)
