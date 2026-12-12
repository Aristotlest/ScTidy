"""R oracle for fgsea_gsea.run_fgsea_gsea: clusterProfiler 4.22 GSEA() on enrichit 0.2.7.

Fixtures: benchmarks/cp_gsea/exporter.R (R 4.6.2, clusterProfiler 4.22.0, enrichit 0.2.7,
qvalue 2.46.0). ``kernel_*`` are ``enrichit:::gsea_multilevel_cpp`` on pre-scaled integer
ranks; ``cp_*`` are full ``GSEA()`` tables. The all-positive ``pos`` data (87% ties, zero
ranks) reach a multilevel level that contains an NS = 0 sample, which compares equal to
every score; its order then depends on the exact libstdc++ ``std::sort`` algorithm.
"""
from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import pytest

from sctidy.stats import _fgsea_core as core
from sctidy.stats.fgsea_gsea import GSEA_PUBLIC_COLUMNS, run_fgsea_gsea

FIX = Path(__file__).resolve().parents[1] / 'fixtures' / 'cp_gsea' / 'fixture'
RTOL = 1e-10
R_NAMES = {new: old for old, new in GSEA_PUBLIC_COLUMNS.items()}  # scTidy -> clusterProfiler


def _read(name):
    return pd.read_csv(FIX / name, sep='\t', float_precision='round_trip',
                       keep_default_na=False, na_values=['NA'])


def _stats(name):
    d = _read(name)
    return pd.Series(d['stat'].to_numpy(dtype=float), index=d['gene'].astype(str))


def _t2g(name):
    d = _read(name)
    out = {}
    for term, gene in zip(d['term'].astype(str), d['gene'].astype(str)):
        out.setdefault(term, []).append(gene)
    return out


def _close(got, ref):
    got, ref = np.asarray(got, dtype=float), np.asarray(ref, dtype=float)
    np.testing.assert_array_equal(np.isnan(got), np.isnan(ref))
    m = ~np.isnan(ref)
    np.testing.assert_allclose(got[m], ref[m], rtol=RTOL, atol=0)


@pytest.fixture(scope='module')
def main():
    names = _read('main_t2n.tsv')
    return (_stats('main_stats.tsv'), _t2g('main_t2g.tsv'),
            dict(zip(names.iloc[:, 0].astype(str), names.iloc[:, 1].astype(str))))


@pytest.fixture(scope='module')
def pos():
    return _stats('pos_stats.tsv'), _t2g('pos_t2g.tsv')


def test_fixture_versions():
    v = json.loads((FIX / 'versions.json').read_text())
    assert (v['R'], v['clusterProfiler'], v['enrichit'], v['qvalue']) == (
        '4.6.2', '4.22.0', '0.2.7', '2.46.0')


@pytest.mark.parametrize('ranks,out,t2g,kwargs', [
    ('kernel_ranks.tsv', 'kernel_eps0.tsv', 'main_t2g.tsv', dict(sample_size=101, seed=42, eps=0.0)),
    ('kernel_ranks.tsv', 'kernel_eps10.tsv', 'main_t2g.tsv', dict(sample_size=101, seed=7, eps=1e-10)),
    ('kernel_ranks_half.tsv', 'kernel_half.tsv', 'main_t2g.tsv',
     dict(sample_size=51, seed=123456789, eps=0.0, n_perm_simple=500)),
    ('kernel_ranks.tsv', 'kernel_pos.tsv', 'main_t2g.tsv',
     dict(sample_size=101, seed=99, eps=0.0, score_type=core.SCORE_POS)),
    ('kernel_ranks.tsv', 'kernel_neg.tsv', 'main_t2g.tsv',
     dict(sample_size=101, seed=99, eps=0.0, score_type=core.SCORE_NEG)),
    ('kernel_pos_ranks.tsv', 'kernel_unbalanced.tsv', 'pos_t2g.tsv',
     dict(sample_size=101, seed=31, eps=0.0)),
])
def test_multilevel_kernel(ranks, out, t2g, kwargs):
    r = _read(ranks)
    pos = {g: i for i, g in enumerate(r['gene'].astype(str))}
    ref = _read(out)
    t2g = _read(t2g)
    sets = []
    for term in ref['ID']:
        members = dict.fromkeys(t2g.loc[t2g['term'] == term, 'gene'].astype(str))
        sets.append([pos[g] for g in members if g in pos])
    es, nes, p, size, err = core.enrichit_gsea_multilevel_cpp(r['stat'].to_numpy(), sets, **kwargs)
    np.testing.assert_array_equal(size, ref['setSize'].to_numpy())
    for got, col in ((es, 'enrichmentScore'), (nes, 'NES'), (p, 'pvalue'), (err, 'log2err')):
        _close(got, ref[col])


CASES = [
    ('cp_all', 'main', dict(eps=0.0, p_value_cutoff=1.0, random_seed=6), True),
    ('cp_cut', 'main', dict(eps=0.0, p_value_cutoff=0.05, random_seed=6), True),
    ('cp_default', 'main', dict(min_gene_set_size=15, max_gene_set_size=200, random_seed=11), False),
    ('cp_exp_half', 'main', dict(exponent=0.5, eps=0.0, p_value_cutoff=1.0, enrichit_seed=True), False),
    ('cp_seed_int', 'main', dict(eps=0.0, p_value_cutoff=1.0, enrichit_seed=2026), False),
    ('cp_pos_dropna', 'pos', dict(eps=0.0, p_value_cutoff=1.0, random_seed=8), False),
    ('cp_pos_reportna', 'pos', dict(eps=0.0, p_value_cutoff=1.0, random_seed=8, report_na=True), False),
]


def _r_warning_text(line):
    """enrichit warnings name R arguments and columns; scTidy names the Python ones."""
    return (line.replace('reportNA = TRUE', 'report_na=True').replace('nPermSimple', 'n_perm_simple')
            .replace('pvalue, NES and log2err', 'p_value, nes and log2err'))


@pytest.mark.parametrize('name,data,kwargs,named', CASES)
def test_clusterprofiler_gsea_table(main, pos, name, data, kwargs, named):
    stats, sets = (main[0], main[1]) if data == 'main' else pos
    if named:
        kwargs = dict(kwargs, term_names=main[2])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        got = run_fgsea_gsea(stats, gene_sets=sets, **kwargs)
    ref_warn = (FIX / f'{name}_warnings.txt').read_text().splitlines()
    assert [str(w.message) for w in caught] == [_r_warning_text(x) for x in ref_warn]
    ref = _read(f'{name}.tsv').rename(columns={'pvalue': 'p_value', 'p.adjust': 'adjusted_p_value', 'qvalue': 'q_value'})
    assert list(got.index) == list(got['term_id'])
    got = got.rename(columns=R_NAMES)  # compare under clusterProfiler names
    assert list(got.columns) == list(ref.columns)
    for col in ('ID', 'Description', 'setSize', 'rank', 'leading_edge', 'core_enrichment'):
        assert got[col].astype(str).tolist() == ref[col].astype(str).tolist(), col
    for col in ('enrichmentScore', 'NES', 'p_value', 'adjusted_p_value', 'q_value', 'log2err'):
        _close(got[col], ref[col])


def test_seed_modes_are_recorded(main):
    stats, sets, _ = main
    kw = dict(gene_sets=sets, eps=0.0, p_value_cutoff=1.0)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        assert run_fgsea_gsea(stats, enrichit_seed=True, **kw).attrs['sctidy']['seed'] == 12345
        assert run_fgsea_gsea(stats, enrichit_seed=2026, **kw).attrs['sctidy']['seed'] == 2026
        a = run_fgsea_gsea(stats, random_seed=6, **kw)
        b = run_fgsea_gsea(stats, random_seed=6, **kw)
    pd.testing.assert_frame_equal(a, b)


def test_unsorted_input_warns_and_sorts(main):
    stats, sets, _ = main
    kw = dict(gene_sets=sets, eps=0.0, p_value_cutoff=1.0, random_seed=6)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        ref = run_fgsea_gsea(stats, **kw)
    before = stats.iloc[::-1].copy()
    shuffled = stats.iloc[::-1]
    with pytest.warns(UserWarning, match='not sorted in descending order'):
        got = run_fgsea_gsea(shuffled, **kw)
    pd.testing.assert_frame_equal(got, ref)
    pd.testing.assert_series_equal(shuffled, before)


def test_input_contract(main):
    stats, sets, _ = main
    with pytest.raises(ValueError, match='No gene can be mapped'):
        run_fgsea_gsea(stats, gene_sets={'x': ['nope'] * 20})
    with pytest.raises(ValueError, match='ranking has no order'):
        run_fgsea_gsea(pd.Series(0.0, index=stats.index), gene_sets=sets)
    with pytest.raises(ValueError, match='eps'):
        run_fgsea_gsea(stats, gene_sets=sets, eps=2.0)
    with pytest.raises(ValueError, match='score_type'):
        run_fgsea_gsea(stats, gene_sets=sets, score_type='up')
    with pytest.raises(TypeError, match='report_na'):
        run_fgsea_gsea(stats, gene_sets=sets, report_na=1)
    with pytest.raises(ValueError, match='seed'):
        run_fgsea_gsea(stats, gene_sets=sets, enrichit_seed=2 ** 40)
    with pytest.raises(ValueError, match='p_adjust_method'):
        run_fgsea_gsea(stats, gene_sets=sets, p_adjust_method='nope')
    empty = run_fgsea_gsea(stats, gene_sets=sets, min_gene_set_size=1000)
    assert empty.empty and list(empty.columns) == [
        'term_id', 'term_description', 'gene_set_size', 'enrichment_score', 'nes', 'p_value', 'adjusted_p_value',
        'q_value', 'rank', 'leading_edge', 'core_enrichment', 'log2err']
