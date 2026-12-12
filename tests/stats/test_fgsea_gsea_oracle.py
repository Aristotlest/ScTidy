"""R oracle for fgsea_gsea (fgsea 1.40.0 fgseaMultilevel, R 4.6.2).

Fixtures: benchmarks/fgsea_multilevel/exporter.R. ``run_fgsea_gsea`` (clusterProfiler 4.22 /
enrichit 0.2.7) has its own oracle in tests/stats/test_cp_gsea_r_oracle.py.
"""
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import pytest

from sctidy.stats import _fgsea_core as core
from sctidy._r.stats import p_adjust
from sctidy.stats.fgsea_gsea import (
    FGSEA_PUBLIC_COLUMNS,
    _RLecuyer,
    _prepare_stats,
    fgsea_multilevel,
    run_fgsea_gsea,
)

FIX = Path(__file__).resolve().parents[2] / 'tests' / 'fixtures' / 'fgsea_multilevel' / 'fixture'
RTOL = 1e-10


def _read(name):
    return pd.read_csv(FIX / name, sep='\t', float_precision='round_trip',
                       keep_default_na=False, na_values=['NA'])


def _stats(name):
    d = _read(name)
    return pd.Series(d['stat'].to_numpy(dtype=float), index=d['gene'].astype(str))


def _sets(name):
    d = _read(name)
    out = {}
    for term, gene in zip(d['term'].astype(str), d['gene'].astype(str)):
        out.setdefault(term, []).append(gene)
    return out


def _kernel_stats(name):
    """fgsea 1.40 ``pp$stats``: |stat| scaled to integers (fixture stats are already sorted)."""
    return _prepare_stats(_stats(name).to_numpy(), 1.0)


def _close(got, ref):
    got, ref = np.asarray(got, dtype=float), np.asarray(ref, dtype=float)
    np.testing.assert_array_equal(np.isnan(got), np.isnan(ref))
    m = ~np.isnan(ref)
    np.testing.assert_allclose(got[m], ref[m], rtol=RTOL, atol=0)


def _check_fgsea(got, ref):
    got = got.rename(columns={new: old for old, new in FGSEA_PUBLIC_COLUMNS.items()})  # back to fgsea names
    assert list(got['pathway']) == list(ref['pathway'])
    assert list(got['size']) == list(ref['size'])
    for col, ref_col in (('p_value', 'pval'), ('fdr', 'padj'), ('log2err', 'log2err'), ('ES', 'ES'), ('NES', 'NES')):
        _close(got[col], ref[ref_col])
    edges = ['' if v != v else str(v) for v in ref['leadingEdge']]
    assert ['/'.join(e) for e in got['leadingEdge']] == edges


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return fn(*args, **kwargs)


@pytest.fixture(scope='module')
def main():
    return _stats('main_stats.tsv'), _sets('main_sets.tsv')


def test_mt19937_reference_value():
    st = core.mt_new(5489)
    for _ in range(9999):
        core.mt_next(st)
    assert core.mt_next(st) == 4123659995
    ref = np.random.MT19937()
    ref._legacy_seeding(20240521)
    st = core.mt_new(20240521)
    raw = ref.random_raw(700)
    assert [core.mt_next(st) for _ in range(700)] == raw.tolist()


def test_lecuyer_stream_matches_r():
    # RNGkind("L'Ecuyer-CMRG"); set.seed(5); runif(2)  (R 4.4.3 and R 4.6.2 / BiocParallel 1.48,
    # as inside bplapply workers)
    rng = _RLecuyer(5)
    np.testing.assert_allclose([rng.unif_rand(), rng.unif_rand()],
                               [0.35002392851863456, 0.1508154774479613], rtol=0, atol=1e-16)


@pytest.mark.parametrize('case,iterations,seed', [('main', 50, 777), ('small', 200, 31)])
def test_cumulative_batch_kernel_is_exact(case, iterations, seed):
    stats = _kernel_stats(f'{case}_stats.tsv')
    ref = _read(f'kernel_batch_{case}.tsv')
    out = core.gsea_stat_cumulative_batch(stats, ref['score'].to_numpy(),
                                          ref['size'].to_numpy(dtype=np.int64),
                                          iterations, seed, 0)
    for i, col in enumerate(('leEs', 'geEs', 'leZero', 'geZero', 'leZeroSum', 'geZeroSum')):
        np.testing.assert_array_equal(out[i], ref[col].to_numpy())


def test_cumulative_statistic_kernel_is_exact():
    stats = _kernel_stats('main_stats.tsv')
    got = core.gsea_stat_cumulative(stats, np.array([17, 3, 2500, 40, 999, 1, 2999]), 0)
    np.testing.assert_array_equal(got, np.loadtxt(FIX / 'kernel_cumulative.txt'))


def test_multilevel_kernel():
    ref = _read('kernel_multilevel.tsv')
    stats = _kernel_stats('main_stats.tsv').astype(np.int64)
    for sign, rows in ((False, slice(0, 4)), (True, slice(4, 8))):
        p, ok, err = core.fgsea_multilevel_cpp([0.45, -0.38, 0.62, 0.2], stats, 40, 101, 999, 0.0, sign)
        _close(p, ref['cppMPval'].to_numpy()[rows])
        _close(err, ref['log2err'].to_numpy()[rows])
        assert ok.tolist() == ref['cppIsCpGeHalf'].astype(str).str.upper().eq('TRUE').to_numpy()[rows].tolist()
    small = _kernel_stats('small_stats.tsv').astype(np.int64)
    p, ok, err = core.fgsea_multilevel_cpp([0.5, -0.5], small, 30, 101, 12345, 1e-3, False)
    _close(p, ref['cppMPval'].to_numpy()[8:])
    _close(err, ref['log2err'].to_numpy()[8:])
    with pytest.raises(TypeError, match='integer'):
        core.fgsea_multilevel_cpp([0.45], stats + 0.5, 40, 101, 999, 0.0, False)


def test_fgsea_multilevel_main_eps0(main):
    stats, sets = main
    got = _quiet(fgsea_multilevel, stats, sets, min_gene_set_size=10, max_gene_set_size=500, eps=0.0, random_seed=1)
    _check_fgsea(got, _read('main_fgsea.tsv'))
    assert got.attrs['sctidy']['method'] == 'fgseaMultilevel'


def test_fgsea_multilevel_default_eps_and_gsea_param(main):
    stats, sets = main
    got = _quiet(fgsea_multilevel, stats, sets, min_gene_set_size=10, max_gene_set_size=500, gsea_param=0.5,
                 random_seed=5)
    _check_fgsea(got, _read('param_fgsea.tsv'))


def test_fgsea_single_pathway_uses_r_permutations(main):
    stats, sets = main
    got = fgsea_multilevel(stats, {'top_mid': sets['top_mid']}, min_gene_set_size=10, max_gene_set_size=500,
                           eps=0.0, random_seed=3)
    _check_fgsea(got, _read('single_fgsea.tsv'))


def test_fgsea_small_universe_ties_and_zeros():
    with pytest.warns(UserWarning, match='ties in the preranked stats'):
        got = fgsea_multilevel(_stats('small_stats.tsv'), _sets('small_sets.tsv'), min_gene_set_size=10,
                               max_gene_set_size=49, eps=0.0, random_seed=4)
    _check_fgsea(got, _read('small_fgsea.tsv'))


def test_p_adjust_matches_r_formulas():
    p = np.array([0.01, np.nan, 0.04, 0.03, 0.2, 0.04, 0.9])
    # R 4.4.3 output of p.adjust(p, m) for the vector above
    ref = {
        'BH': [0.06, np.nan, 0.06, 0.06, 0.24, 0.06, 0.9],
        'bonferroni': [0.06, np.nan, 0.24, 0.18, 1.0, 0.24, 1.0],
        'holm': [0.06, np.nan, 0.16, 0.15, 0.4, 0.16, 0.9],
        'hochberg': [0.06, np.nan, 0.12, 0.12, 0.4, 0.12, 0.9],
        'hommel': [0.06, np.nan, 0.12, 0.09, 0.4, 0.12, 0.9],
        'BY': [0.147, np.nan, 0.147, 0.147, 0.588, 0.147, 1.0],
        'none': [0.01, np.nan, 0.04, 0.03, 0.2, 0.04, 0.9],
    }
    for method, values in ref.items():
        np.testing.assert_allclose(p_adjust(p, method), values, rtol=1e-12, equal_nan=True)


def test_input_contract(main):
    stats, sets = main
    with pytest.raises(TypeError):
        fgsea_multilevel(stats.to_numpy(), sets)
    bad = stats.copy()
    bad.iloc[0] = np.inf
    with pytest.raises(ValueError, match='finite'):
        fgsea_multilevel(bad, sets)
    with pytest.raises(ValueError, match='No gene can be mapped'):
        run_fgsea_gsea(stats, gene_sets={'x': ['nope'] * 20})
    empty = fgsea_multilevel(stats, {'tiny': list(stats.index[:3])}, min_gene_set_size=10)
    assert empty.empty and list(empty.columns) == [
        'term_id', 'p_value', 'fdr', 'log2err', 'es', 'nes', 'gene_set_size', 'leading_edge_genes']
    with pytest.raises(ValueError, match='sums to zero'):
        fgsea_multilevel(pd.Series(0.0, index=stats.index), sets)
    before = stats.copy()
    _quiet(fgsea_multilevel, stats, {'null_c': sets['null_c']}, random_seed=2)
    pd.testing.assert_series_equal(stats, before)
