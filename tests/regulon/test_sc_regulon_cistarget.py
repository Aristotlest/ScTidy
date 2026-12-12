"""Synthetic stdlib-unittest contracts for the native (Dask-free) cisTarget port.

Numerical parity with the original pySCENIC/ctxcore packages is covered by
tests/regulon/test_regulon_native_oracle.py (subprocess oracle).
"""
import hashlib
import random
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from sctidy.regulon import cistarget as api


def synthetic_inputs(directory):
    """Create only synthetic resources in a caller-owned temporary directory."""
    import pyarrow as pa
    import pyarrow.feather as feather
    genes = ['TF_A', 'TF_B'] + [f'G{i:03d}' for i in range(198)]
    groups = [genes[2:22], genes[22:42]]
    rg = np.random.default_rng(20261106)
    x = np.linspace(1., 5., 32)
    expr = pd.DataFrame(rg.uniform(1, 5, (32, 200)), columns=genes,
                        index=[f'synthetic_cell_{i}' for i in range(32)])
    expr['TF_A'] = x
    expr['TF_B'] = x
    for g in groups[0]:
        expr[g] = x + rg.normal(0, .02, 32)
    for g in groups[1]:
        expr[g] = 6 - x + rg.normal(0, .02, 32)
    adj = pd.DataFrame([(tf, g, 2. + i / 20) for tf, gg in zip(genes[:2], groups)
                        for i, g in enumerate(gg)], columns=['TF', 'target', 'importance'])
    motif_ids = [f'SYNTHETIC_MOTIF_{i:02d}' for i in range(16)]
    ranks = []
    for i in range(16):
        if i < 2:
            leading = [genes[i]] + groups[i]
            order = leading + [g for g in genes if g not in leading]
        else:
            leading = [g for g in genes if g not in set(genes[:2] + groups[0] + groups[1])]
            order = list(rg.permutation(leading)) + genes[:2] + groups[0] + groups[1]
        ranks.append({g: j for j, g in enumerate(order)})
    rank_path = Path(directory) / 'synthetic.genes_vs_motifs.rankings.feather'
    feather.write_feather(pa.table({**{g: pa.array([r[g] for r in ranks], type=pa.int16())
                                      for g in genes}, 'motifs': pa.array(motif_ids)}), rank_path)
    headers = ['#motif_id', 'motif_name', 'motif_description', 'source_name', 'source_version',
               'gene_name', 'motif_similarity_qvalue', 'similar_motif_id',
               'similar_motif_description', 'orthologous_identity', 'orthologous_gene_name',
               'orthologous_species', 'description']
    anno_path = Path(directory) / 'synthetic-motif-annotations.tsv'
    rows = [[m, m, 'explicitly synthetic', 'synthetic_oracle', '1', tf, '0', '', '', '1', tf,
             'synthetic', 'gene is directly annotated'] for m in motif_ids for tf in genes[:2]]
    anno_path.write_text('\t'.join(headers) + '\n' + '\n'.join('\t'.join(r) for r in rows) + '\n')
    return expr, adj, dict(ranking_paths=[rank_path], motif_annotations_path=anno_path,
                          expression_scale='normalized', rank_threshold=100, auc_threshold=.1)


def small_inputs():
    return (pd.DataFrame([[1., 2., 3.], [2., 3., 4.]], index=['c1', 'c2'], columns=['TF', 'g', 'h']),
            pd.DataFrame({'TF': ['TF'], 'target': ['g'], 'importance': [2.]}))


def motif():
    df = api._empty_motif()
    row = [.5, 3.5, np.nan, np.nan, 'gene is directly annotated',
           frozenset({'activating', 'test'}), [('TF', 1.), ('g', 2.)], 2.]
    return pd.DataFrame([row], columns=df.columns,
                        index=pd.MultiIndex.from_tuples([('TF', 'M')], names=['TF', 'MotifID']))


class Noncopyable:
    def __deepcopy__(self, memo):
        raise AssertionError('must not deepcopy arbitrary attrs')


class Guards(unittest.TestCase):
    def call(self, x=None, adj=None, **kwargs):
        a, b = small_inputs()
        params = dict(ranking_paths=['unused'], motif_annotations_path='unused', expression_scale='normalized')
        params.update(kwargs)
        return api.run_pyscenic_cistarget(a if x is None else x, b if adj is None else adj, **params)

    def test_expression_representation(self):
        x, _ = small_inputs()
        for dtype in (bool, object, complex, 'Float64', 'Int64', pd.SparseDtype(float)):
            with self.subTest(dtype=str(dtype)), self.assertRaises(TypeError):
                self.call(x=x.astype(dtype))
        for value in (-1., np.nan, np.inf):
            y = x.copy(); y.iloc[0, 0] = value
            with self.assertRaises(ValueError): self.call(x=y)
        y = x / 3
        with self.assertRaisesRegex(ValueError, 'integer'): self.call(x=y, expression_scale='counts')
        for y in (x.iloc[:1], x.iloc[:0], x.iloc[:, :0]):
            with self.assertRaises(ValueError): self.call(x=y)
        with self.assertRaises(TypeError): self.call(x=[])

    def test_axes_and_adjacency(self):
        x, adj = small_inputs()
        for axis in (0, 1):
            for bad in (None, 1, '', ' ', x.axes[axis][1]):
                y = x.set_axis([bad] + list(x.axes[axis][1:]), axis=axis)
                with self.assertRaises(ValueError): self.call(x=y)
        for y in (adj.assign(rho=.9), adj.drop(columns='TF'), pd.concat([adj, adj]),
                  adj.assign(target='TF'), adj.assign(target='absent')):
            with self.assertRaises(ValueError): self.call(adj=y)
        for dtype in (bool, object, complex, 'Float64', pd.SparseDtype(float)):
            y = adj.copy(); y['importance'] = y.importance.astype(dtype)
            with self.assertRaises(TypeError): self.call(adj=y)
        for value in (-1., np.inf, np.nan):
            with self.assertRaises(ValueError): self.call(adj=adj.assign(importance=value))
        for col in ('TF', 'target'):
            for value in ('', ' ', None, 1):
                with self.assertRaises(ValueError): self.call(adj=adj.assign(**{col: value}))

    def test_parameters_even_empty(self):
        _, adj = small_inputs()
        invalid = {'n_jobs': [True, 2, 1.0], 'rank_threshold': [True, 0, 1.5],
                   'min_genes': [True, 0], 'auc_threshold': [True, 0, 1.1, np.nan],
                   'nes_threshold': [0, True, np.inf], 'rho_threshold': [0, 1, True],
                   'motif_similarity_fdr_cutoff': [-1, 1.1, True],
                   'orthologous_identity_threshold': [-1, np.nan, True],
                   'thresholds': [[], [.5, .5], [True], [0], [1], '.5'],
                   'top_n_targets': [[], [True], [0], [2, 2]],
                   'top_n_regulators': [[], [1.5]], 'mask_dropouts': [0, None],
                   'keep_only_activating': [1, 'yes'], 'weighted_recovery': [1],
                   'expression_scale': ['log', None]}
        for key, values in invalid.items():
            for value in values:
                with self.subTest(key=key, value=value), self.assertRaises((TypeError, ValueError)):
                    self.call(adj=adj.iloc[:0], **{key: value})

    def test_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'rank'; p.write_text('synthetic invalid feather')
            q = Path(tmp) / 'rank.part'; q.write_text('incomplete')
            for paths in ('string', [], ['https://example.invalid/x'], [q], [tmp], [p, p], [p, p.parent / '.' / p.name]):
                with self.assertRaises((TypeError, ValueError)): self.call(ranking_paths=paths)
            for path in (q, tmp, 'https://example.invalid/a', 'missing'):
                with self.assertRaises((TypeError, ValueError)):
                    self.call(ranking_paths=[p], motif_annotations_path=path)

    def test_motif_schema_empty_dtype(self):
        empty = api._empty_motif()
        result = api.finalize_pyscenic_regulons(empty)
        self.assertEqual(list(result.columns), ['regulon', 'tf', 'target', 'weight'])
        self.assertEqual(result.weight.dtype, np.dtype('float64'))
        for bad in (empty.reset_index(), empty.droplevel(0, axis=1), empty.drop(columns=[('Enrichment', 'AUC')])):
            with self.assertRaises(ValueError): api.finalize_pyscenic_regulons(bad)
        bad = empty.astype({('Enrichment', 'AUC'): object})
        with self.assertRaises(TypeError): api.finalize_pyscenic_regulons(bad)
        with self.assertRaises(TypeError): api.finalize_pyscenic_regulons('csv')

    def test_typed_payload(self):
        invalid = {'Context': ["frozenset({'activating'})", frozenset(), frozenset({'activating', 'repressing'}),
                               frozenset({'other'}), {'activating'}, frozenset({1, 'activating'})],
                   'TargetGenes': ["[('g',1)]", [], [('g', True)], [('g', '1')], [('g', np.inf)],
                                   [('g', -1.)], [('g', 1.), ('g', 2.)], [['g', 1]], [(None, 1.)]],
                   'Annotation': [[], {}], 'AUC': [np.inf, -1], 'RankAtMax': [.5],
                   'MotifSimilarityQvalue': [2.], 'OrthologousIdentity': [-1.]}
        for col, values in invalid.items():
            for value in values:
                x = motif(); x.iat[0, x.columns.get_loc(('Enrichment', col))] = value
                with self.subTest(col=col, value=value), self.assertRaises((TypeError, ValueError)):
                    api.finalize_pyscenic_regulons(x)

    def test_detach_without_attrs(self):
        x = motif(); x.attrs['evil'] = Noncopyable()
        y = api._motif_table(x)
        self.assertEqual(y.attrs, {})
        y.iat[0, y.columns.get_loc(('Enrichment', 'TargetGenes'))].append(('new', 1.))
        original_payload = x._mgr.iget(x.columns.get_loc(('Enrichment', 'TargetGenes'))).array[0]
        self.assertEqual(len(original_payload), 2)

    def test_lazy_backend_error(self):
        import builtins
        original = builtins.__import__
        def missing(name, *args, **kwargs):
            if name.split('.')[0] in ('pyarrow', 'dask', 'distributed', 'pyscenic', 'ctxcore'):
                raise ImportError('injected')
            return original(name, *args, **kwargs)
        with patch('builtins.__import__', side_effect=missing):
            # Finalization needs neither pyarrow nor any legacy backend.
            self.assertEqual(set(api.finalize_pyscenic_regulons(motif()).regulon), {'TF(+)'})
            with tempfile.TemporaryDirectory() as tmp:
                p = Path(tmp) / 'x.genes_vs_motifs.rankings.feather'; p.write_text('x')
                q = Path(tmp) / 'a.tbl'; q.write_text('x')
                with self.assertRaisesRegex(ImportError, 'pyarrow'):
                    self.call(ranking_paths=[p], motif_annotations_path=q)


# Capability probe is explicit; importing the production module itself is lazy.
def native_status():
    try:
        with api._rng_state():
            api._backend()
        return True, ''
    except ImportError as exc:
        return False, str(exc)


NATIVE, REASON = native_status()


@unittest.skipUnless(NATIVE, 'pyarrow unavailable for Feather rankings: ' + REASON)
class Native(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='sctidy-ctx-fixture-')
        self.addCleanup(self.tmp.cleanup)
        self.x, self.adj, self.kw = synthetic_inputs(self.tmp.name)

    def call(self, **kw):
        params = dict(self.kw, keep_only_activating=False)
        params.update(kw)
        return api.run_pyscenic_cistarget(self.x, self.adj, **params)

    def assert_rng(self, py, numpy):
        self.assertEqual(py, random.getstate())
        now = np.random.get_state()
        self.assertEqual(numpy[0], now[0]); np.testing.assert_array_equal(numpy[1], now[1])
        self.assertEqual(numpy[2:], now[2:])

    def test_repeated_frozen_and_actual_aucell(self):
        from sctidy.regulon._pyscenic_native import df2regulons
        from sctidy.regulon.inference import run_pyscenic_aucell
        py, numpy = random.getstate(), np.random.get_state()
        x_before, adj_before = self.x.copy(), self.adj.copy()
        positive = self.call()
        repeated = self.call()
        self.assert_rng(py, numpy)
        pd.testing.assert_frame_equal(self.x, x_before); pd.testing.assert_frame_equal(self.adj, adj_before)
        pd.testing.assert_frame_equal(positive, repeated)
        self.assertEqual(len(positive), 10)
        membership = api.finalize_pyscenic_regulons(positive)
        canonical = membership.rename(columns={'tf': 'TF'}).sort_values(['regulon', 'target']).reset_index(drop=True)
        direct = pd.DataFrame([(r.name, r.transcription_factor, g, float(w))
                    for r in df2regulons(positive) for g, w in r.gene2weight.items()],
                    columns=['regulon', 'TF', 'target', 'weight']).sort_values(['regulon', 'target']).reset_index(drop=True)
        pd.testing.assert_frame_equal(canonical, direct)
        self.assertEqual(len(membership), 42)
        # Frozen digest recorded from the original pySCENIC 0.12.1/ctxcore 0.2.0 run on this fixture.
        self.assertEqual(hashlib.sha256(canonical.to_json(orient='split').encode()).hexdigest(),
                         '1f79b2b25d088e65b642cd2de8c1ea5f0f7bc12d5b9f55b9446c276be6a6cb18')
        self.assertEqual(set(membership.regulon), {'TF_A(+)', 'TF_B(-)'})
        self.assertTrue((membership.loc[membership.target.isin(['TF_A', 'TF_B']), 'weight'] == 1.).all())
        scores = run_pyscenic_aucell(self.x, membership, expression_scale='normalized', auc_threshold=.1)
        self.assertEqual(scores.shape, (32, 2)); self.assertTrue(np.isfinite(scores.to_numpy()).all())
        self.assertTrue(all(isinstance(c, frozenset) for c in positive[('Enrichment', 'Context')]))

    def test_default_activating_and_empty_paths(self):
        default = api.run_pyscenic_cistarget(self.x, self.adj, **self.kw)
        self.assertEqual(set(api.finalize_pyscenic_regulons(default).regulon), {'TF_A(+)'})
        for kw in ({'nes_threshold': 99.}, {'min_genes': 500}):
            empty = self.call(**kw)
            self.assertTrue(empty.empty); self.assertTrue(api.finalize_pyscenic_regulons(empty).empty)
        empty = api.run_pyscenic_cistarget(self.x, self.adj.iloc[:0], **self.kw)
        self.assertTrue(empty.empty)
        for adj in (self.adj, self.adj.iloc[:0]):
            with self.assertRaisesRegex(ValueError, 'rank cutoff'):
                api.run_pyscenic_cistarget(self.x, adj, **dict(self.kw, rank_threshold=5000))
        with self.assertRaises(Exception):
            broken = Path(self.tmp.name) / 'bad.feather'; broken.write_text('not feather')
            self.call(ranking_paths=[broken])

    def test_finalizer_maxweight_extended_and_attrs(self):
        native = self.call()
        duplicate = native.iloc[[0, 0]].copy()
        pos = duplicate.columns.get_loc(('Enrichment', 'TargetGenes'))
        duplicate.iat[0, pos] = [('SHARED', 2.), ('LOW', 1.)]
        duplicate.iat[1, pos] = [('SHARED', 7.), ('HIGH', 4.)]
        # Native extended naming uses annotation text, not a hand-built name.
        duplicate[('Enrichment', 'Annotation')] = 'synthetic orthologous annotation'
        duplicate.attrs['evil'] = Noncopyable()
        result = api.finalize_pyscenic_regulons(duplicate)
        self.assertEqual(result.loc[result.target == 'SHARED', 'weight'].item(), 7.)
        self.assertEqual(set(result.regulon), {duplicate.index[0][0] + '(+)'})
        self.assertEqual(result.attrs, {})
        result.loc[:, 'weight'] = 0.
        self.assertEqual(duplicate.to_numpy(copy=False)[1, pos][0][1], 7.)
        work = api._motif_table(duplicate); work.iat[0, pos].append(('MUTATE', 1.))
        self.assertEqual(len(duplicate.to_numpy(copy=False)[0, pos]), 2)
        for context in (frozenset(), frozenset({'activating', 'repressing'})):
            bad = api._motif_table(native)
            bad.iat[0, bad.columns.get_loc(('Enrichment', 'Context'))] = context
            with self.assertRaisesRegex(ValueError, 'exactly one sign'): api.finalize_pyscenic_regulons(bad)

    def test_forwarding(self):
        backend = api._backend()
        module_spy = unittest.mock.Mock(wraps=backend['modules_from_adjacencies'])
        prune_spy = unittest.mock.Mock(wraps=backend['prune2df'])
        annotation_spy = unittest.mock.Mock(wraps=backend['load_motif_annotations'])
        modified = dict(backend, modules_from_adjacencies=module_spy, prune2df=prune_spy,
                        load_motif_annotations=annotation_spy)
        py, numpy = random.getstate(), np.random.get_state()
        with patch.object(api, '_backend', return_value=modified):
            self.call(thresholds=(.7,), top_n_targets=(30,), top_n_regulators=(2,),
                      motif_similarity_fdr_cutoff=.02, orthologous_identity_threshold=.2,
                      rho_threshold=.04, weighted_recovery=True)
            self.call()
        first = module_spy.call_args_list[0].kwargs
        self.assertEqual((first['thresholds'], first['top_n_targets'], first['top_n_regulators']), ((.7,), (30,), (2,)))
        self.assertEqual(first['rho_threshold'], .04)
        self.assertFalse(first['keep_only_activating'])
        self.assertTrue(module_spy.call_args.kwargs['rho_mask_dropouts'])
        self.assertEqual(annotation_spy.call_args_list[0].kwargs,
                         dict(motif_similarity_fdr=.02, orthologous_identity_threshold=.2))
        self.assertTrue(prune_spy.call_args_list[0].kwargs['weighted_recovery'])
        self.assertFalse(prune_spy.call_args.kwargs['weighted_recovery'])
        self.assertTrue(prune_spy.call_args.kwargs['filter_for_annotation'])
        self.assertEqual((prune_spy.call_args.kwargs['rank_threshold'], prune_spy.call_args.kwargs['auc_threshold']),
                         (100, .1))
        self.assert_rng(py, numpy)

    def test_failure_restores_rng(self):
        real = api._backend()
        def draw_fail(*a, **kw):
            random.random(); np.random.random()
            raise RuntimeError('injected failure')
        py, numpy = random.getstate(), np.random.get_state()
        with patch.object(api, '_backend', return_value=dict(real, prune2df=draw_fail)):
            with self.assertRaisesRegex(RuntimeError, 'injected'): self.call()
        self.assert_rng(py, numpy)

    def test_coverage_and_unassessable(self):
        real = api._backend()
        from sctidy.regulon._ctxcore_native import Regulon
        def modules(genes):
            return [Regulon(name='TF_A', transcription_factor='TF_A', gene2weight={g: 1. for g in genes},
                            context=frozenset({'activating'}))]
        for genes, allowed in ((['TF_A', 'G000', 'missing1', 'missing2', 'missing3'], False),
                               (['TF_A', 'G000', 'G001', 'G002', 'missing'], True)):
            modified = dict(real, modules_from_adjacencies=lambda *a, **kw: modules(genes),
                            prune2df=lambda *a, **kw: api._empty_motif())
            with patch.object(api, '_backend', return_value=modified):
                if allowed:
                    with self.assertWarnsRegex(UserWarning, '4/5'): self.call()
                else:
                    with self.assertRaisesRegex(ValueError, r"below 80%: module '.+' has 2/5 genes in ranking database '.+'; .*Restrict"): self.call()
        self.x.loc[:, 'TF_A'] = 0.
        with self.assertWarnsRegex(UserWarning, 'unassessable'):
            self.call()


if __name__ == '__main__':
    unittest.main()
