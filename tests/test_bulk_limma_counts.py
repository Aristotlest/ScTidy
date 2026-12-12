"""Synthetic shared-fit acceptance; no R or real scientific inputs."""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from numpy.testing import assert_allclose

from sctidy.stats import bulk_limma as bulk
from sctidy._vendor.expression_filter import filter_by_expr
from sctidy._vendor.tmm import filter_by_cpm


class BulkLimmaCountsTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(76251)
        mu = rng.uniform(40, 400, 180)[:, None] * np.array([.8, 1, 1.2, .9, 1.3, 1.1, .7, 1.2, 1.])[None, :]
        mu[:20, 3:6] *= 4
        mu[20:40, 6:] *= .25
        values = rng.negative_binomial(35, 35/(35+mu))
        values[-3:] = 0
        values[-4] = 1
        self.c = pd.DataFrame(values, index=[f'g{i}' for i in range(180)],
                              columns=[f's{i}' for i in range(9)])
        self.m = pd.DataFrame({'group': ['A']*3+['B']*3+['C']*3,
                               'unit': [f'u{i}' for i in range(9)]}, index=self.c.columns)
        self.comparisons = ['B-A', 'A-B', '(B+C)/2-A', '2*B-A-C']

    def run_model(self, c=None, m=None, comparisons=None, **kwargs):
        return bulk.run_bulk_limma(
            self.c if c is None else c, self.m if m is None else m,
            self.comparisons if comparisons is None else comparisons,
            **dict(dict(condition='group', biological_unit='unit', tmm_reference_sample='s0'), **kwargs))

    def test_shared_chain_weighted_and_ols_oracles(self):
        names = ['filter_by_expr', 'tmm_normalization', 'voom', 'lm_fit', 'contrasts_fit', 'e_bayes']
        from contextlib import ExitStack
        with ExitStack() as stack:
            mocks = {n: stack.enter_context(patch.object(bulk, n, wraps=getattr(bulk, n))) for n in names}
            out = self.run_model()
            for mock in mocks.values():
                self.assertEqual(mock.call_count, 1)
        self.assertEqual(set(out), {'df', 'plot', 'fit', 'weighted_fit', 'voom', 'design', 'contrasts',
                                    'sample_metadata', 'libraries', 'filter', 'normalization', 'fdr_scope'})
        self.assertEqual(list(out['design']), ['A', 'B', 'C'])
        assert_allclose(out['contrasts'], [[-1, 1, -1, -1], [1, -1, .5, 2], [0, 0, .5, -1]])
        x = out['design'].to_numpy()
        e, w = out['voom']['E'], out['voom']['weights']
        coefficients, variances, standard = [], [], []
        for y, weights in zip(e, w):
            root = np.sqrt(weights)
            b = np.linalg.lstsq(x*root[:, None], y*root, rcond=None)[0]
            coefficients.append(b)
            variances.append(np.sum(weights*(y-x@b)**2)/(len(x)-x.shape[1]))
            cov = np.linalg.inv(x.T@(weights[:, None]*x))
            standard.append(np.sqrt(np.diag(out['contrasts'].to_numpy().T@cov@out['contrasts'].to_numpy())))
        assert_allclose(coefficients, out['weighted_fit']['coefficients'], rtol=2e-12, atol=2e-12)
        assert_allclose(variances, out['weighted_fit']['sigma']**2, rtol=2e-12, atol=2e-12)
        assert_allclose(np.array(coefficients)@out['contrasts'], out['fit']['coefficients'], atol=2e-12)
        assert_allclose(standard, out['fit']['stdev_unscaled'], rtol=2e-12, atol=2e-12)
        assert_allclose(out['fit']['df_residual'], 6)
        keep = out['df']['B-A'].passed_filter.to_numpy()
        assert_allclose(e, np.log2((self.c.to_numpy()[keep]+.5)/(
            out['libraries'].effective_library_size.to_numpy()[None, :]+1)*1e6), rtol=0, atol=0)
        assert_allclose(out['libraries'].effective_library_size,
                        out['libraries'].library_size*out['libraries'].norm_factor)
        self.assertTrue(np.all(np.isfinite(w) & (w > 0)))
        # Unit observation weights reduce the same wrapper to OLS on voom E.
        real = bulk.voom
        def unit_weights(*args, **kwargs):
            v = real(*args, **kwargs)
            v['weights'] = np.ones_like(v['weights'])
            return v
        with patch.object(bulk, 'voom', side_effect=unit_weights):
            ordinary = self.run_model()
        b = np.linalg.lstsq(x, ordinary['voom']['E'].T, rcond=None)[0].T
        assert_allclose(b, ordinary['weighted_fit']['coefficients'], atol=2e-12)

    def test_reverse_composite_alignment_and_nonmutation(self):
        c, m = self.c.copy(deep=True), self.m.copy(deep=True)
        out = self.run_model(m=self.m.iloc[::-1])
        pd.testing.assert_frame_equal(out['sample_metadata'], self.m)
        a, reverse, composite = [out['df'][n] for n in self.comparisons[:3]]
        assert_allclose(a.log_fc, -reverse.log_fc, equal_nan=True, atol=2e-12)
        for column in ['p_value', 'fdr']:
            assert_allclose(a[column], reverse[column], equal_nan=True, atol=2e-12)
        assert_allclose(composite.log_fc.to_numpy()[a.passed_filter],
                        out['weighted_fit']['coefficients']@np.array([-1, .5, .5]), atol=2e-12)
        self.assertGreater(a.loc[:19, 'log_fc'].median(), 1)
        perm = self.run_model(c=self.c.iloc[:, ::-1], m=self.m.iloc[[3, 0, 7, 1, 8, 6, 4, 2, 5]])
        for name in self.comparisons:
            stats = ['log_fc', 'ave_expr', 't', 'p_value', 'fdr', 'log_odds', 'fold_change']
            assert_allclose(out['df'][name][stats], perm['df'][name][stats],
                            equal_nan=True, rtol=2e-10, atol=2e-10)
            self.assertEqual(out['df'][name]['regulation'].tolist(), perm['df'][name]['regulation'].tolist())
        categorical = self.m.copy()
        categorical['group'] = pd.Categorical(categorical.group, categories=['Z', 'C', 'B', 'A'])
        pd.testing.assert_frame_equal(out['design'], self.run_model(m=categorical)['design'])
        pd.testing.assert_frame_equal(self.c, c)
        pd.testing.assert_frame_equal(self.m, m)

    def test_two_group_contrast_is_independent_of_group_order(self):
        # The merged API replaces the former reference/contrast two-group entry:
        # 'B-A' and 'A-B' are exact sign flips with identical evidence.
        c, m = self.c.iloc[:, :6], self.m.iloc[:6]
        for filt in ['cpm', 'filter_by_expr']:
            for method in ['TMM', 'TMMwsp']:
                with self.subTest(filter=filt, method=method):
                    args = dict(filter_method=filt, tmm_method=method, trim_lfc=.2,
                                trim_sum=.1, tmm_reference_sample='s0', min_count=8,
                                min_total_count=12, large_n=2, min_prop=.8)
                    if filt == 'cpm':
                        args.update(min_cpm=10, min_samples=2)
                    out = self.run_model(c=c, m=m, comparisons=['B-A', 'A-B'], **args)
                    forward, reverse = out['df']['B-A'], out['df']['A-B']
                    assert_allclose(forward['log_fc'], -reverse['log_fc'], equal_nan=True, atol=1e-12)
                    for stat in ['ave_expr', 'p_value', 'fdr', 'log_odds']:
                        assert_allclose(forward[stat], reverse[stat], equal_nan=True, atol=1e-12)
                    flipped = forward['regulation'].map({'up': 'down', 'down': 'up'}).fillna(forward['regulation'])
                    self.assertEqual(flipped.tolist(), reverse['regulation'].tolist())

    def test_filtering_and_na_bh_family(self):
        real = bulk.e_bayes
        def inject(*args, **kwargs):
            fit = real(*args, **kwargs)
            fit['p_value'][:4, 0] = [np.nan, .001, .02, .04]
            fit['p_value'][:, 1] = np.nan
            return fit
        with patch.object(bulk, 'e_bayes', side_effect=inject):
            out = self.run_model()
        mask = filter_by_expr(self.c, group=self.m.group).to_numpy()
        self.assertEqual(out['filter']['required_samples'], 3)
        for name, table in out['df'].items():
            np.testing.assert_array_equal(table.passed_filter, mask)
            self.assertEqual(table.gene_id.tolist(), self.c.index.tolist())
            self.assertTrue(table.loc[~mask].iloc[:, 2:].isna().all().all())
            p = table.loc[mask, 'p_value'].to_numpy()
            filled = np.where(np.isnan(p), 1, p)
            order = np.argsort(filled)
            q = np.minimum.accumulate((filled[order]*len(p)/np.arange(1, len(p)+1))[::-1])[::-1].clip(0, 1)
            actual = table.loc[mask, 'fdr'].to_numpy()[order]
            valid = ~np.isnan(p[order])
            assert_allclose(actual[valid], q[valid], rtol=2e-14)
            self.assertTrue(np.isnan(actual[~valid]).all())
        cpm = self.run_model(filter_method='cpm', min_cpm=10, min_samples=2)
        np.testing.assert_array_equal(cpm['df']['B-A'].passed_filter,
                                      filter_by_cpm(self.c, min_cpm=10, min_samples=2))
        auto = self.run_model(tmm_reference_sample=None)
        self.assertIn(auto['normalization']['reference_sample'], self.c.columns)

    def test_invalid_counts(self):
        for value in [-1, .5, np.nan, np.inf, float(2**53)]:
            with self.subTest(value=value):
                c = self.c.astype(float)
                c.iloc[0, 0] = value
                with self.assertRaises(ValueError):
                    self.run_model(c=c)
        for dtype in [bool, complex, str]:
            with self.assertRaises(ValueError):
                self.run_model(c=self.c.astype(dtype))
        c = self.c.copy()
        c.iloc[:, 0] = 0
        with self.assertRaises(ValueError):
            self.run_model(c=c)
        c.iloc[-1, 0] = 1
        with self.assertRaisesRegex(ValueError, 'zero library after'):
            self.run_model(c=c)
        c = self.c.copy()
        c.iloc[:2, :] = 2**52
        with self.assertRaises(ValueError):
            self.run_model(c=c)
        for axis in ['index', 'columns']:
            c = self.c.copy()
            setattr(c, axis, ['duplicate']*len(getattr(c, axis)))
            with self.assertRaises(ValueError):
                self.run_model(c=c)
        with self.assertRaises(TypeError):
            self.run_model(c=self.c.to_numpy())

    def test_invalid_metadata_comparisons_and_options(self):
        invalid_meta = [self.m.iloc[:-1], pd.concat([self.m, self.m.iloc[:1]])]
        for column, value in [('unit', 'same'), ('group', 'A'), ('group', None),
                               ('group', 'has.dot'), ('group', 'class')]:
            m = self.m.copy()
            m[column] = value
            invalid_meta.append(m)
        m = self.m.copy()
        m.iloc[0, 0] = 'D'
        invalid_meta.append(m)
        m = self.m.copy()
        m.loc['extra'] = ['A', 'extra']
        invalid_meta.append(m)
        for m in invalid_meta:
            with self.assertRaises(ValueError):
                self.run_model(m=m)
        for comparisons in [[], 'B-A', ['B-A', 'B-A'], ['D-A'], ['A*A'],
                            ['A/B'], ['A+1'], ['A-A'], ['__import__("os")'],
                            ['A[0]'], ['A**2'], ['True*A'], ['A/0'], ['1e309*A']]:
            with self.subTest(comparisons=comparisons), self.assertRaises(ValueError):
                self.run_model(comparisons=comparisons)
        for args in [dict(filter_method='bad'), dict(min_cpm=1), dict(min_samples=2),
                     dict(filter_method='cpm'), dict(min_count=True), dict(min_prop=2),
                     dict(large_n=0), dict(min_count=1e12), dict(trim_lfc=.5),
                     dict(trim_sum=-1), dict(tmm_method='bad'), dict(tmm_reference_sample='absent'),
                     dict(condition='unit'), dict(biological_unit='missing')]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                self.run_model(**args)

    def test_invalid_backend_statistics_and_weights(self):
        real = bulk.e_bayes
        for value in [np.inf, -.01, 1.01]:
            def inject(*args, **kwargs):
                fit = real(*args, **kwargs)
                fit['p_value'][0, 0] = value
                return fit
            with patch.object(bulk, 'e_bayes', side_effect=inject), self.assertRaisesRegex(ValueError, 'P values'):
                self.run_model()
        real_voom = bulk.voom
        def zero_weights(*args, **kwargs):
            v = real_voom(*args, **kwargs)
            v['weights'][0, 0] = 0
            return v
        with patch.object(bulk, 'voom', side_effect=zero_weights), self.assertRaisesRegex(ValueError, 'weights'):
            self.run_model()


if __name__ == '__main__':
    unittest.main()
