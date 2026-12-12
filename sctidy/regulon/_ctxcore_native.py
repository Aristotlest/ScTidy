"""Minimal native ctxcore pieces used by scTidy's pySCENIC-compatible workflow.

Ported from ctxcore 0.2.0 (Copyright Bram Van de Sande, Gert Hulselmans and
contributors; GPL-3.0; see licenses/ctxcore/). Ported: genesig.py
GeneSignature/Regulon (genes, weights, add, union, noweights, copy),
recovery.py (derive_rank_cutoff, rcc2d, recovery, weighted_auc1d, auc2d,
aucs, leading_edge), rnkdb.py FeatherRankingDatabase, ctdb.py Feather v2
detection/filename typing/index-column discovery/subset loading and
datatypes.py RegionOrGeneIDs ordering. Modifications: plain Python classes
replace attrs/frozendict/cytoolz/yaml (same ordering and merge semantics);
only the pyarrow engine is retained; polars, scores databases, GMT/YAML IO and
caching are not ported. Numba kernels are kept verbatim except that
weighted_auc1d sums with sctidy._utils.numba_sum.sequential_sum instead of np.sum
(same value as a clean np.sum, but independent of fastmath code compiled
earlier in the process; see that module).
"""
import os
import re
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from numba import jit

from sctidy._utils.numba_sum import sequential_sum


def _mapping(genes):
    # ctxcore.genesig.convert: mapping or (gene, weight) pairs -> insertion-ordered
    # dict (later duplicates overwrite in place); bare strings get weight 1.0.
    if isinstance(genes, dict):
        return dict(genes)
    genes = list(genes)
    if all(isinstance(n, tuple) for n in genes):
        return dict(genes)
    if all(isinstance(n, str) for n in genes):
        return dict(zip(genes, [1.0] * len(genes)))
    raise TypeError('gene2weight must be a mapping, (gene, weight) pairs or gene IDs')


def _merge_max(left, right):
    # cytoolz.merge_with(max, a, b): keys in first-appearance order, max of values.
    out = {}
    for d in (left, right):
        for k, v in d.items():
            out.setdefault(k, []).append(v)
    return {k: max(v) for k, v in out.items()}


class Regulon:
    """Immutable-by-convention TF regulon (ctxcore.genesig.Regulon subset)."""

    __slots__ = ('name', 'gene2weight', 'transcription_factor', 'context', 'score')

    def __init__(self, name, gene2weight, transcription_factor, context=frozenset(), score=0.0):
        if len(name) == 0:
            raise ValueError("A gene signature must have a non-empty name.")
        gene2weight = _mapping(gene2weight)
        if len(gene2weight) == 0:
            raise ValueError("A gene signature must have at least one gene.")
        if len(transcription_factor) == 0:
            raise ValueError("A regulon must have a transcription factor.")
        self.name = name
        self.gene2weight = gene2weight
        self.transcription_factor = transcription_factor
        self.context = frozenset(context)
        self.score = score

    def copy(self, **kwargs):
        args = dict(name=self.name, gene2weight=self.gene2weight, transcription_factor=self.transcription_factor,
                    context=self.context, score=self.score)
        args.update(kwargs)
        return Regulon(**args)

    @property
    def genes(self):
        # Sorted by weight descending; Python's sort is stable for ties.
        return tuple(g for g, _ in sorted(self.gene2weight.items(), key=lambda kv: kv[1], reverse=True))

    @property
    def weights(self):
        return tuple(w for _, w in sorted(self.gene2weight.items(), key=lambda kv: kv[1], reverse=True))

    def add(self, gene_symbol, weight=1.0):
        return self.copy(gene2weight=list(self.gene2weight.items()) + [(gene_symbol, weight)])

    def noweights(self):
        return self.copy(gene2weight=self.genes)

    def union(self, other):
        assert self.transcription_factor == other.transcription_factor, \
            "Union of two regulons is only possible when same factor."
        return self.copy(name=f"({self.name} | {other.name})" if self.name != other.name else self.name,
                         gene2weight=_merge_max(self.gene2weight, other.gene2weight),
                         context=self.context.union(other.context), score=max(self.score, other.score))

    def __len__(self):
        return len(self.gene2weight)

    def __contains__(self, item):
        return item in self.gene2weight

    def __getitem__(self, item):
        return self.gene2weight[item]


def derive_rank_cutoff(auc_threshold: float, total_genes: int, rank_threshold: Optional[int] = None) -> int:
    if not rank_threshold:
        rank_threshold = total_genes - 1
    assert 0 < rank_threshold < total_genes, \
        f"Rank threshold must be an integer between 1 and {total_genes:d}."
    assert 0.0 < auc_threshold <= 1.0, "AUC threshold must be a fraction between 0.0 and 1.0."
    rank_cutoff = int(round(auc_threshold * total_genes))
    assert 0 < rank_cutoff <= rank_threshold, (
        f"An AUC threshold of {auc_threshold:f} corresponds to {rank_cutoff:d} top "
        f"ranked genes/regions in the database. Please increase the rank threshold "
        "or decrease the AUC threshold.")
    return rank_cutoff - 1


def rcc2d(rankings, weights, rank_threshold):
    n_features = rankings.shape[0]
    rccs = np.empty(shape=(n_features, rank_threshold))
    for row_idx in range(n_features):
        rccs[row_idx, :] = np.cumsum(np.bincount(rankings[row_idx, :], weights=weights)[:rank_threshold])
    return rccs


def recovery(rnk, total_genes, weights, rank_threshold, auc_threshold, no_auc=False):
    rank_cutoff = derive_rank_cutoff(auc_threshold, total_genes, rank_threshold)
    rankings = rnk.values
    weights = np.insert(weights, len(weights), 0.0)
    n_features = len(rnk.index)
    rankings = np.append(rankings, np.full(shape=(n_features, 1), fill_value=total_genes), axis=1)
    rccs = rcc2d(rankings, weights, rank_threshold)
    if no_auc:
        return rccs, np.array([])
    maxauc = float((rank_cutoff + 1) * weights.sum())
    assert maxauc > 0
    return rccs, rccs[:, :rank_cutoff].sum(axis=1) / maxauc


@jit(nopython=True)
def weighted_auc1d(ranking, weights, rank_cutoff, max_auc):
    filter_idx = ranking < rank_cutoff
    x = ranking[filter_idx]
    y = weights[filter_idx]
    sort_idx = np.argsort(x)
    x = np.concatenate((x[sort_idx], np.full((1,), rank_cutoff, dtype=np.int_)))
    y = y[sort_idx].cumsum()
    return sequential_sum(np.diff(x) * y) / max_auc


def auc2d(rankings, weights, rank_cutoff, max_auc):
    n_features = rankings.shape[0]
    out = np.empty(shape=(n_features,), dtype=np.float64)
    for row_idx in range(n_features):
        out[row_idx] = weighted_auc1d(rankings[row_idx, :], weights, rank_cutoff, max_auc)
    return out


def aucs(rnk, total_genes, weights, auc_threshold):
    rank_cutoff = derive_rank_cutoff(auc_threshold, total_genes)
    maxauc = float((rank_cutoff + 1) * weights.sum())
    assert maxauc > 0
    return auc2d(rnk.values, weights, rank_cutoff, maxauc)


def leading_edge(rcc, avg2stdrcc, ranking, genes, weights=None):
    rank_at_max = np.argmax(rcc - avg2stdrcc)
    sorted_idx = np.argsort(ranking)
    sranking = ranking[sorted_idx]
    gene_ids = genes[sorted_idx]
    filtered_idx = sranking <= rank_at_max
    pairs = list(zip(gene_ids[filtered_idx],
                     weights[sorted_idx][filtered_idx] if weights is not None else sranking[filtered_idx]))
    return pairs, rank_at_max


# --- Feather v2 cisTarget ranking database (pyarrow engine) ------------------

_KIND = re.compile(r"^(motifs|tracks)_vs_(regions|genes)$|^(regions|genes)_vs_(motifs|tracks)$")


def is_feather_v1_or_v2(path):
    with open(path, "rb") as fh:
        fh.seek(0, 0)
        head = fh.read(6)
        fh.seek(-6, 2)
        foot = fh.read(6)
    if head == foot == b"ARROW1":
        return 2
    if head[0:4] == foot[2:] == b"FEA1":
        return 1
    return None


def get_ct_db_type_from_ct_db_filename(path):
    path = Path(path)
    scores_or_rankings = column_kind = row_kind = None
    for suffix in path.suffixes:
        suffix = suffix[1:]
        if suffix in ("scores", "rankings"):
            scores_or_rankings = suffix
        else:
            m = _KIND.match(suffix)
            if m:
                if m.group(1, 2) != (None, None):
                    column_kind, row_kind = m.group(1, 2)
                elif m.group(3, 4) != (None, None):
                    column_kind, row_kind = m.group(3, 4)
    if scores_or_rankings and column_kind and row_kind:
        return scores_or_rankings, column_kind, row_kind
    raise ValueError(
        f'cisTarget database filename "{path}" does not end with '
        '".((motifs|tracks)_vs_(regions|genes)|(regions|genes)_vs_(motifs|tracks)).(scores|rankings).feather".')


class FeatherRankingDatabase:
    """Whole-genome rankings (rows: motifs/tracks; columns: genes), 0-based ranks."""

    def __init__(self, fname, name):
        import pyarrow as pa
        import pyarrow.feather as pf
        import pyarrow.ipc as ipc

        assert name, "Name must be specified."
        assert os.path.isfile(fname), f'Database "{fname}" doesn\'t exist.'
        self.name = name
        self._fname = fname
        version = is_feather_v1_or_v2(fname)
        if not version:
            raise ValueError(f'"{fname}" is not a cisTarget Feather database in Feather v1 or v2 format.')
        if version == 1:
            raise ValueError(f'"{fname}" is a cisTarget Feather database in Feather v1 format, which is not supported '
                             'anymore. Convert it to Feather v2 format.')
        with pa.memory_map(str(fname), 'r') as source:
            schema = ipc.open_file(source).schema
        column_names, dtypes = list(schema.names), list(schema.types)
        index_idx = index_name = None
        for column_idx, column_name in zip(range(len(column_names) - 1, -1, -1), column_names[::-1]):
            if column_name in {"motifs", "tracks", "regions", "genes"}:
                index_idx, index_name = column_idx, column_name
                row_names = pf.read_table(source=fname, columns=[column_idx], memory_map=False,
                                          use_threads=False).column(0).to_pylist()
                break
        if not index_name or not index_idx:
            raise ValueError(f'"{fname}" is not a cisTarget database file as it does not contain a "motifs", '
                             '"tracks", "regions" or "genes" column.')
        names = column_names[0:index_idx] + column_names[index_idx + 1:]
        column_dtype = list(set(dtypes[0:index_idx] + dtypes[index_idx + 1:]))
        if len(column_dtype) != 1:
            raise ValueError(f"Only one dtype is allowed for {names[0:10]} ...: {column_dtype}")
        column_dtype = column_dtype[0]
        if column_dtype in (pa.int16(), pa.int32()):
            kind = "rankings"
        elif column_dtype == pa.float32():
            kind = "scores"
        else:
            raise ValueError(f'Unsupported dtype "{column_dtype}" for cisTarget database.')
        kind_from_name, column_kind, row_kind = get_ct_db_type_from_ct_db_filename(fname)
        if kind_from_name != kind:
            raise ValueError(f'cisTarget database "{fname}" claims to contain {kind_from_name} based on '
                             f'the filename, but contains {kind}.')
        if row_kind != index_name:
            raise ValueError(f'cisTarget database "{fname}" claims to contain {row_kind} based on the '
                             f'filename, but contains {index_name}.')
        if column_kind not in ("regions", "genes"):
            raise ValueError(f'cisTarget database "{fname}" has the wrong type. The transposed version is needed.')
        if kind != "rankings":
            raise ValueError(f'cisTarget database "{fname}" contains scores; a rankings database is required.')
        # RegionOrGeneIDs: collapse duplicates, keep first-appearance order.
        self.genes = tuple(dict.fromkeys(names))
        self.total_genes = len(self.genes)
        self._row_kind = index_name
        self._column_kind = column_kind
        self._row_names = row_names

    @property
    def geneset(self):
        return set(self.genes)

    def load(self, gs):
        """Rankings of the signature genes found in the database; gene columns sorted."""
        import pyarrow.feather as pf
        found = sorted(self.geneset.intersection(set(gs.genes)))
        columns = list(found) + [self._row_kind]
        table = pf.read_table(source=self._fname, columns=columns, memory_map=False, use_threads=False)
        # read_table returns file order; ctxcore selects the sorted IDs explicitly.
        frame = pd.DataFrame(data=table.select(columns).to_pandas(use_threads=False))
        frame.set_index(self._row_kind, inplace=True)
        frame.rename_axis(columns=self._column_kind, inplace=True)
        return frame
