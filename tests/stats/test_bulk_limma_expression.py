"""Synthetic continuous-expression contracts; independent OLS, not an R oracle."""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from numpy.testing import assert_allclose

from sctidy.stats import bulk_limma as bl


class ExpressionLimmaTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(5107)
        self.e = pd.DataFrame(rng.normal(3, .6, (120, 9)),
                              index=[f'g{i}' for i in range(120)],
                              columns=[f's{i}' for i in range(9)])
        self.e.iloc[:20, 3:6] += 2
        self.e.iloc[20:40, 6:] -= 3
        self.m = pd.DataFrame({'sample_id': self.e.columns,
                               'groups_': ['A']*3+['B']*3+['C']*3,
                               'batch': range(9)})
        self.comps = ['B-A', 'A-B', '(B+C)/2-A', 'C-A']

    def run_model(self, e=None, m=None, comparisons=None, **kw):
        return bl.run_bulk_limma_expression(
            self.e if e is None else e, self.m if m is None else m,
            self.comps if comparisons is None else comparisons,
            **dict({'log_transform': False}, **kw))

    def test_ols_shared_fit_reverse_and_linear_combination(self):
        with patch.object(bl, 'lm_fit', wraps=bl.lm_fit) as lm, \
             patch.object(bl, 'contrasts_fit', wraps=bl.contrasts_fit) as con, \
             patch.object(bl, 'e_bayes', wraps=bl.e_bayes) as eb, \
             patch.object(bl, 'voom', side_effect=AssertionError('no voom')), \
             patch.object(bl, 'tmm_normalization', side_effect=AssertionError('no TMM')), \
             patch.object(bl, 'filter_by_expr', side_effect=AssertionError('no filtering')):
            out = self.run_model()
        self.assertEqual((lm.call_count, con.call_count, eb.call_count), (1, 1, 1))
        self.assertEqual(eb.call_args.kwargs, {'trend': False, 'robust': False})
        self.assertEqual(set(out), {'df', 'plot', 'fit', 'coefficients', 'df_residual', 'provenance', 'design', 'contrasts', 'sample_metadata'})
        x = out['design'].to_numpy()
        beta = np.linalg.lstsq(x, self.e.to_numpy().T, rcond=None)[0].T
        weights = out['contrasts'].to_numpy()
        assert_allclose(out['fit']['coefficients'], beta @ weights, atol=1e-13)
        residual = self.e.to_numpy()-beta@x.T
        assert_allclose(out['fit']['sigma']**2, (residual**2).sum(axis=1)/6, atol=1e-13)
        assert_allclose(out['fit']['stdev_unscaled'],
                        np.tile(np.sqrt(np.diag(weights.T@np.linalg.inv(x.T@x)@weights)), (120, 1)))
        a, b, c, d = [out['df'][name] for name in self.comps]
        assert_allclose(a.log_fc, -b.log_fc, atol=1e-13)
        assert_allclose(a.t, -b.t, atol=1e-12)
        assert_allclose(a['p_value'], b['p_value'], atol=1e-13)
        assert_allclose(c.log_fc, (a.log_fc+d.log_fc)/2, atol=1e-13)
        for i, table in enumerate(out['df'].values()):
            self.assertEqual(table.columns.tolist(), ['gene_id', 'log_fc', 'ave_expr', 't', 'p_value',
                                                     'fdr', 'log_odds', 'fold_change', 'regulation'])
            self.assertEqual(table.gene_id.tolist(), self.e.index.tolist())
            assert_allclose(table.ave_expr, self.e.mean(axis=1))
            assert_allclose(table.log_odds, out['fit']['lods'][:, i])
            assert_allclose(table.fold_change, 2**table.log_fc)

    def test_alignment_gene_column_scales_nonmutation(self):
        e0, m0 = self.e.copy(deep=True), self.m.copy(deep=True)
        base = self.run_model()
        m = pd.concat([self.m.iloc[::-1], pd.DataFrame({'sample_id': ['extra'],
                            'groups_': [None], 'batch': [999]})], ignore_index=True)
        out = self.run_model(self.e.iloc[:, ::-1], m)
        self.assertEqual(out['design'].columns.tolist(), ['A', 'B', 'C'])
        self.assertEqual(out['sample_metadata'].sample_id.tolist(), self.e.columns[::-1].tolist())
        self.assertEqual(out['sample_metadata'].columns.tolist(), self.m.columns.tolist())
        for name in self.comps:
            assert_allclose(base['df'][name].log_fc, out['df'][name].log_fc, atol=1e-13)
            assert_allclose(base['df'][name]['p_value'], out['df'][name]['p_value'], atol=1e-12)
        positive = np.exp2(self.e+3)-1
        # The signed, already transformed branch is deliberately exercised above.
        self.assertTrue((self.e.to_numpy() < 0).any())
        logged = self.run_model(positive, log_transform=True)
        for name in self.comps:
            assert_allclose(base['df'][name].log_fc, logged['df'][name].log_fc, atol=1e-13)
        with_gene = self.e.reset_index(names='gene')
        for selector in ['gene', 0, np.int64(0)]:
            out = self.run_model(with_gene, gene_column=selector)
            pd.testing.assert_frame_equal(base['df']['B-A'], out['df']['B-A'])
        pd.testing.assert_frame_equal(self.e, e0)
        pd.testing.assert_frame_equal(self.m, m0)
        out['sample_metadata'].iloc[0, 2] = -99
        pd.testing.assert_frame_equal(self.m, m0)

    def test_safe_linear_parser(self):
        valid = bl._expression_contrasts(['2*(B-A)/4', '-A + (B+C)/2', 'A+1-1'], ['A', 'B', 'C'])
        assert_allclose(valid.to_numpy(), [[-.5, -1, 1], [.5, .5, 0], [0, .5, 0]])
        invalid = ['', ' ', 'A-A', '0*A', 'A+1', 'A/0', 'A/1e-999',
                   'A*B', 'A/(B-B+1)', '(A-A)*B', 'A**2', 'A//2', 'A%2',
                   '__import__("os")', 'A.real', 'A[0]', 'D-A', 'True*A',
                   '1e309*A', '1e308*A*1e308', '[A]', 'A if True else B',
                   'A;B', 'lambda: A', 'A'+'+0'*150, 'A'*4097]
        for text in invalid:
            with self.subTest(text=text[:40]), self.assertRaises(ValueError):
                bl._expression_contrasts([text], ['A', 'B', 'C'])
        for comparisons in [[], ['A', 'A'], ['A', None], 'B-A', {'A'}, 1]:
            with self.subTest(comparisons=comparisons), self.assertRaises(ValueError):
                self.run_model(comparisons=comparisons)

    def test_invalid_expression_and_selectors(self):
        for val in [np.nan, np.inf, -np.inf]:
            e = self.e.copy(); e.iloc[0, 0] = val
            with self.assertRaises(ValueError): self.run_model(e)
        for dtype in [bool, complex, str]:
            with self.assertRaises(ValueError): self.run_model(self.e.astype(dtype))
        with self.assertRaises(ValueError): self.run_model(log_transform=True)
        for e in [self.e.iloc[:0], self.e.iloc[:, :0]]:
            with self.assertRaises(ValueError): self.run_model(e)
        for selector in [True, -1, 100, 0.5, 'absent']:
            with self.assertRaises(ValueError): self.run_model(gene_column=selector)
        for kwargs in [dict(log_transform=1), dict(log_transform=None), dict(log2_fc_cutoff=True),
                       dict(log2_fc_cutoff=-1), dict(log2_fc_cutoff=np.inf),
                       dict(p_value_cutoff=0), dict(p_value_cutoff=1.1), dict(p_value_cutoff=True),
                       dict(p_value_column='q'), dict(sample_column='groups_'),
                       dict(groupby='absent')]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError): self.run_model(**kwargs)
        with self.assertRaises(TypeError): self.run_model(input_type='counts')

    def test_ids_collisions_and_metadata(self):
        for axis in ['columns', 'index']:
            for val in ['duplicate', '', None, 3]:
                e = self.e.copy(); setattr(e, axis, [val]*len(getattr(e, axis)))
                with self.subTest(axis=axis, val=val), self.assertRaises(ValueError): self.run_model(e)
        gene = self.e.reset_index(names='gene'); gene.loc[1, 'gene'] = gene.loc[0, 'gene']
        with self.assertRaises(ValueError): self.run_model(gene, gene_column='gene')
        with self.assertRaises(ValueError): self.run_model(m=self.m.iloc[:-1])
        m = pd.concat([self.m, self.m.iloc[[0]]], ignore_index=True)
        with self.assertRaises(ValueError): self.run_model(m=m)
        m = self.m.copy(); m.columns = ['sample_id', 'groups_', 'groups_']
        with self.assertRaises(ValueError): self.run_model(m=m)
        for value in [None, '', 'A B', 'A-B', 'A.B', '1A', 'class', 'Ａ']:
            m = self.m.copy(); m.loc[0:2, 'groups_'] = value
            with self.subTest(group=value), self.assertRaises(ValueError): self.run_model(m=m)
        m = self.m.copy(); m.loc[0, 'groups_'] = 'D'
        with self.assertRaisesRegex(ValueError, '>=2'): self.run_model(m=m)

    def test_na_bh_zero_and_strict_classification_real_draw(self):
        real = bl.e_bayes
        def inject(*args, **kw):
            fit = real(*args, **kw)
            fit['p_value'][:7, 0] = [np.nan, 0, .05, .01, .01, .01, .01]
            fit['coefficients'][:7, 0] = [2, 2, 2, 0, .5, -.5, .49]
            return fit
        with patch.object(bl, 'e_bayes', side_effect=inject):
            out = self.run_model(comparisons=['B-A'], p_value_column='p_value',
                                 log2_fc_cutoff=.5)
        t = out['df']['B-A']; p = t['p_value'].to_numpy()
        filled = np.where(np.isnan(p), 1, p); order = np.argsort(filled)
        q = np.minimum.accumulate((filled[order]*len(p)/np.arange(1, len(p)+1))[::-1])[::-1].clip(0, 1)
        actual = t['fdr'].to_numpy()[order]; good = ~np.isnan(p[order])
        assert_allclose(actual[good], q[good], atol=1e-15)
        self.assertTrue(np.isnan(t.loc[0, 'fdr']))
        self.assertEqual(t.loc[:6, 'regulation'].tolist(), ['not_significant', 'up', 'not_significant', 'not_significant', 'up', 'down', 'not_significant'])
        plot = out['plot']['B-A']
        self.assertTrue(np.isnan(plot.data.loc[0, 'neg_log10_p']))
        self.assertEqual(plot.data.loc[1, 'neg_log10_p'], -np.log10(np.finfo(float).tiny))
        self.assertEqual(t.loc[1, 'p_value'], 0)
        import matplotlib.pyplot as plt
        fig = plot.draw(); self.assertGreater(len(fig.axes[0].collections), 0); plt.close(fig)
        normal = self.run_model()
        for plot in normal['plot'].values():
            fig = plot.draw(); self.assertGreater(len(fig.axes), 0); plt.close(fig)

    def test_missing_backend_b_and_zero_fc_cutoff(self):
        real = bl.e_bayes
        def inject(*args, **kw):
            fit = real(*args, **kw); fit.pop('lods')
            fit['p_value'][:3, 0] = 0
            fit['coefficients'][:3, 0] = [0, .01, -.01]
            return fit
        with patch.object(bl, 'e_bayes', side_effect=inject):
            t = self.run_model(comparisons=['B-A'], log2_fc_cutoff=0)['df']['B-A']
        self.assertTrue(t.log_odds.isna().all())
        self.assertEqual(t.regulation.iloc[:3].tolist(), ['not_significant', 'up', 'down'])


if __name__ == '__main__':
    unittest.main()
