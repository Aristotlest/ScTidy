"""Synthetic contracts plus numerical comparisons of the native DESeq2 1.54.0 port with R DESeq2 1.54.0."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import warnings

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from sctidy.stats.differential_expression import run_pseudobulk_de
from sctidy.stats.sample_analysis import check_sample_design

from tests import _deseq2_r
from tests import _oracle  # noqa: F401  (R oracle module: conftest marks it r_oracle)
from tests import _paths

STATS = ['base_mean', 'log2_fold_change', 'lfc_se', 'stat', 'p_value', 'fdr']
HAS_R = os.path.exists(_paths.RSCRIPT)


def fixture():
    rng = np.random.default_rng(729)
    means = rng.uniform(20, 100, 100)
    mu = np.tile(means, (8, 1))
    mu[4:, 2:12] *= 4
    values = rng.negative_binomial(15, 15 / (15 + mu)).astype(np.int64)
    values[:, 0] = 0
    values[:, 1] = 1
    obs = pd.DataFrame({'group': ['T'] * 8, 'sample_id': [f's{i}' for i in range(8)],
                        'condition': ['control'] * 4 + ['treated'] * 4,
                        'donor': [f'd{i}' for i in range(4)] * 2,
                        'batch': ['a', 'b'] * 4, 'age': [20, 21, 24, 28, 23, 30, 26, 22]},
                       index=[f'pb{i}' for i in range(8)])
    return ad.AnnData(values, obs=obs, var=pd.DataFrame(index=[f'g{i:03d}' for i in range(100)]))


def run(pb, **kwargs):
    args = dict(source='X', group='T', condition='condition', biological_unit='donor',
                reference='control', contrast='treated')
    args.update(kwargs)
    return run_pseudobulk_de(pb, design_mode='subject_fixed_effect', **args)


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.pb = fixture()

    def bad(self, **kwargs):
        with self.assertRaises((ValueError, TypeError)):
            run(self.pb, **kwargs)

    def test_non_native(self):
        with self.assertRaises(TypeError):
            run(pd.DataFrame())

    def test_positive_integer_parameters(self):
        for key in ['min_count', 'min_samples', 'max_values']:
            for value in [True, np.bool_(True), 0, -1, 2.5, '3']:
                with self.subTest(key=key, value=value):
                    self.bad(**{key: value})
        self.bad(min_samples=9)

    def test_alpha(self):
        for value in [True, 0, 1, np.nan, np.inf, '0.05']:
            self.bad(alpha=value)

    def test_explicit_labels(self):
        for key in ['group', 'condition', 'biological_unit', 'reference', 'contrast']:
            for value in ['', None, 3]:
                self.bad(**{key: value})
        self.bad(reference='treated')

    def test_group_absent(self):
        self.bad(group='t')

    def test_source(self):
        for value in ['counts', 'layer:no', 'raw', None]:
            self.bad(source=value)

    def test_budget_before_dense(self):
        self.pb.X = sparse.csr_matrix(self.pb.X)
        with patch.object(sparse.csr_matrix, 'toarray', side_effect=AssertionError('dense')):
            self.bad(max_values=799)

    def test_sample_ids(self):
        for value in ['', None, 's1']:
            pb = fixture()
            pb.obs['sample_id'] = pb.obs.sample_id.astype(object)
            pb.obs.loc['pb0', 'sample_id'] = value
            with self.assertRaises(ValueError):
                run(pb)

    def test_duplicate_units(self):
        self.pb.obs.loc['pb0', 'donor'] = 'd1'
        self.bad()

    def test_missing_units(self):
        self.pb.obs.loc['pb0', 'donor'] = None
        self.bad()

    def test_no_replication(self):
        self.pb.obs['condition'] = ['control'] + ['treated'] * 7
        self.bad()

    def test_condition_levels(self):
        for values in [['control'] * 8, ['control'] * 3 + ['third'] + ['treated'] * 4,
                       ['control'] * 3 + [None] + ['treated'] * 4]:
            self.pb.obs['condition'] = values
            self.bad()

    def test_role_conflicts(self):
        for args in [dict(condition='sample_id'), dict(condition='group'),
                     dict(biological_unit='condition'), dict(biological_unit='group'),
                     dict(biological_unit='sample_id')]:
            self.bad(**args)

    def test_incomplete_pair(self):
        with self.assertRaisesRegex(ValueError, 'complete'):
            run(self.pb[:-1])

    def test_one_pair(self):
        with self.assertRaisesRegex(ValueError, 'at least 2'):
            run(self.pb[[0, 4]])

    def test_duplicate_pair_condition(self):
        self.pb.obs.loc['pb1', 'donor'] = 'd0'
        with self.assertRaisesRegex(ValueError, 'pair-condition'):
            run(self.pb)

    def test_invalid_unit_ids(self):
        for value in ['', ' ', 2, True, None]:
            pb = fixture()
            pb.obs['donor'] = pb.obs.donor.astype(object)
            pb.obs.loc['pb0', 'donor'] = value
            with self.assertRaises(ValueError):
                run(pb)

    def test_design_guards(self):
        for field, value in [('full_rank', False), ('residual_df', 0),
                             ('residual_df', 4), ('n_samples', 9)]:
            checked = check_sample_design(self.pb.obs, condition='condition',
                biological_unit='donor', pair_column='donor', reference='control')
            checked['design_info'][field] = value
            with patch('sctidy.stats.differential_expression.check_sample_design', return_value=checked):
                self.bad()

    def test_bad_counts(self):
        for value in [-1., .5, np.nan, np.inf, float(2**63)]:
            pb = fixture()
            pb.X = pb.X.astype(float)
            pb.X[0, 2] = value
            with self.assertRaises(ValueError):
                run(pb)
        for dtype in [bool, complex]:
            self.pb.X = fixture().X.astype(dtype)
            self.bad()

    def test_count_total_overflow(self):
        self.pb.X[:] = 2**60
        self.bad()

    def test_noncanonical_overflow(self):
        self.pb.X = sparse.csr_matrix((np.array([2**62, 2**62], dtype=np.int64),
                                      np.array([2, 2]), np.array([0, 2] + [2] * 7)), shape=(8, 100))
        self.bad()

    def test_zero_original_library(self):
        self.pb.X[0, :] = 0
        self.bad()

    def test_zero_library_after_filter(self):
        self.pb.X[0, :] = 0
        self.pb.X[0, 0] = 1
        self.bad()

    def test_all_filtered(self):
        self.bad(min_count=100000)

    def test_axis_ids_and_columns(self):
        for axis in ['obs', 'var']:
            pb = fixture()
            getattr(pb, axis).index = ['same'] * getattr(pb, axis).shape[0]
            with self.assertRaises(ValueError):
                run(pb)
        self.pb.var = pd.DataFrame([[1, 2]] * 100, index=self.pb.var_names, columns=['x', 'x'])
        self.bad()

    def test_raw_columns_validated(self):
        raw = fixture()
        raw.var = pd.DataFrame([[1, 2]] * 100, index=raw.var_names, columns=['x', 'x'])
        self.pb.raw = raw
        self.bad(source='raw')

    def test_backed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'pb.h5ad'
            self.pb.write_h5ad(path)
            backed = ad.read_h5ad(path, backed='r')
            try:
                with self.assertRaisesRegex(ValueError, 'to_memory'):
                    run(backed)
            finally:
                backed.file.close()

    def test_import_without_backend(self):
        code = '''
import builtins
original = builtins.__import__
def blocked(name, *args, **kwargs):
    if name.split('.')[0] in {'pydeseq2', 'scanpy'}:
        raise ImportError('deliberately absent')
    return original(name, *args, **kwargs)
builtins.__import__ = blocked
from sctidy.stats import differential_expression
from tests.stats.test_paired_differential_expression import fixture, run
import sys
result = run(fixture())
assert result.attrs['n_pairs'] == 4 and 'sctidy._vendor.deseq2' in result.attrs['backend']
assert not [m for m in sys.modules if m.split('.')[0] == 'pydeseq2']
'''
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]))
        subprocess.run([sys.executable, '-B', '-c', code], env=env, check=True, capture_output=True, text=True)

    def test_failure_no_mutation(self):
        before = self.pb.copy()
        self.bad(min_count=100000)
        np.testing.assert_array_equal(self.pb.X, before.X)
        pd.testing.assert_frame_equal(self.pb.obs, before.obs)
        pd.testing.assert_frame_equal(self.pb.var, before.var)
        self.assertEqual(dict(self.pb.uns), dict(before.uns))


class NumericalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pb = fixture()
        with warnings.catch_warnings(record=True):
            cls.result = run(cls.pb)

    @unittest.skipUnless(HAS_R, f'R reference Rscript missing: {_paths.RSCRIPT}')
    def test_native_identical_parameters_and_na(self):
        meta = self.pb.obs[['sample_id', 'donor', 'condition']].rename(columns={'donor': 'unit'})
        checked = check_sample_design(meta, condition='condition', biological_unit='unit',
                                      pair_column='unit', reference='control')
        design = checked['design_matrix']
        self.assertIn('repeated_biological_units', checked['diagnostics'].issue.tolist())
        self.assertEqual(checked['design_info']['residual_df'], 3)
        self.assertEqual(self.result.attrs['n_pairs'], 4)
        self.assertEqual(self.result.attrs['sample_to_unit'], dict(zip(meta.sample_id, meta.unit)))
        pd.testing.assert_frame_equal(pd.DataFrame(**self.result.attrs['design_matrix']), design)
        # R DESeq2 1.54.0 with the identical design matrix (DESeq(full = <matrix>); paired designs have no
        # two-group Cook heuristic) and contrast, on the genes that pass the count filter.
        self.assertFalse(self.result.attrs['cooks_two_group_heuristic'])
        with tempfile.TemporaryDirectory() as tmp:
            want, _ = _deseq2_r.deseq2_r(self.pb.X[:, 2:], (design.columns == 'condition[treated]').astype(float),
                                         .05, tmp, x=design.loc[list(meta.sample_id)].to_numpy(dtype=float))
        _deseq2_r.compare_route('run_pseudobulk_de paired', self.result.loc[2:, STATS], want, .05, rtol=1e-10)

    @unittest.skipUnless(HAS_R, f'R reference Rscript missing: {_paths.RSCRIPT}')
    def test_native_matches_r_formula_interface(self):
        # R DESeq2 1.54.0 with DESeq(design = ~ unit + condition): R codes the subject factor with its
        # sorted levels (first as baseline) and puts the condition last. The units are listed out of
        # sorted order here; DESeq2's ridge term (1e-6 on every coefficient) makes the estimates depend
        # on the baseline, so this fails if the route takes the first-listed unit as baseline.
        pb = fixture()
        pb.obs['donor'] = pb.obs['donor'].map({'d0': 'u3', 'd1': 'u1', 'd2': 'u0', 'd3': 'u2'})
        with warnings.catch_warnings(record=True):
            result = run(pb)
        design = pd.DataFrame(**result.attrs['design_matrix'])
        self.assertEqual(design.columns.tolist(),
                         ['intercept', 'unit[u1]', 'unit[u2]', 'unit[u3]', 'condition[treated]'])
        coldata = pd.DataFrame({'unit': pb.obs.donor.to_numpy(), 'condition': pb.obs.condition.to_numpy()})
        with tempfile.TemporaryDirectory() as tmp:
            want, _ = _deseq2_r.deseq2_r(pb.X[:, 2:], [0., 0., 0., 0., 1.], .05, tmp, coldata=coldata,
                                         formula='~ unit + condition')
        _deseq2_r.compare_route('run_pseudobulk_de paired, R formula', result.loc[2:, STATS], want, .05,
                                rtol=1e-10)

    def test_sample_and_group_keys_are_parameters(self):
        pb = self.pb.copy()
        pb.obs = pb.obs.rename(columns={'sample_id': 'pb_sample', 'group': 'celltype'})
        with warnings.catch_warnings(record=True):
            renamed = run(pb, sample_column='pb_sample', groupby='celltype')
        pd.testing.assert_frame_equal(renamed, self.result, check_exact=True)
        self.assertEqual((renamed.attrs['design_mode'], renamed.attrs['sample_column']),
                         ('subject_fixed_effect', 'pb_sample'))
        with self.assertRaisesRegex(ValueError, 'no extra covariates'):
            run(self.pb, categorical_covariates=['batch'])
        with self.assertRaisesRegex(ValueError, 'design_mode must be one of'):
            run_pseudobulk_de(self.pb, source='X', group='T', condition='condition',
                              biological_unit='donor', reference='control', contrast='treated',
                              design_mode='paired')

    def test_order_filter_schema(self):
        self.assertEqual(self.result.columns.tolist(), ['feature_id'] + STATS + ['passed_filter'])
        self.assertEqual(self.result.feature_id.tolist(), self.pb.var_names.tolist())
        self.assertTrue(self.result.loc[:1, STATS].isna().all().all())
        self.assertEqual(self.result.passed_filter.tolist(), [False] * 2 + [True] * 98)
        self.assertGreater(self.result.loc[2:11, 'log2_fold_change'].median(), 1)

    def test_contrast_reversal(self):
        reverse = run(self.pb, reference='treated', contrast='control')
        np.testing.assert_allclose(reverse.log2_fold_change, -self.result.log2_fold_change,
                                   rtol=1e-4, atol=1e-4, equal_nan=True)

    def test_shuffled_rows(self):
        pb = self.pb[[6, 1, 4, 3, 0, 7, 2, 5]]
        result = run(pb)
        np.testing.assert_allclose(result[STATS], self.result[STATS], rtol=1e-4, atol=1e-4, equal_nan=True)
        self.assertEqual(result.attrs['sample_ids'], pb.obs.sample_id.tolist())
        self.assertEqual(result.attrs['biological_units'], pb.obs.donor.tolist())

    def test_dense_csr_layer_view_no_copy(self):
        pb = fixture()
        pb.layers['counts'] = sparse.csr_matrix(pb.X)
        before = pb.copy()
        with patch.object(ad.AnnData, 'copy', side_effect=AssertionError('whole copy')):
            result = run(pb[:], source='layer:counts')
            csr = ad.AnnData(X=sparse.csr_matrix(pb.X), obs=pb.obs, var=pb.var)
            result_csr = run(csr)
        for r in [result, result_csr]:
            np.testing.assert_allclose(r[STATS], self.result[STATS], equal_nan=True)
        np.testing.assert_array_equal(pb.X, before.X)
        np.testing.assert_array_equal(pb.layers['counts'].data, before.layers['counts'].data)
        pd.testing.assert_frame_equal(pb.obs, before.obs)

    def test_raw_different_axis(self):
        full = fixture()
        full.raw = full.copy()
        pb = full[:, 10:].copy()
        result = run(pb, source='raw')
        self.assertEqual(result.feature_id.tolist(), full.raw.var_names.tolist())
        np.testing.assert_allclose(result[STATS], self.result[STATS], equal_nan=True)

    def test_other_group_nan_ignored(self):
        extra = fixture()
        extra.obs_names = [f'other{i}' for i in range(8)]
        extra.obs['group'] = 'other'
        extra.obs['donor'] = None
        extra.X = np.full(extra.shape, np.nan)
        combined = ad.concat([self.pb, extra])
        result = run(combined)
        np.testing.assert_allclose(result[STATS], self.result[STATS], equal_nan=True)
        self.assertTrue(np.isnan(combined.X[8:]).all())

    def test_special_names_levels_metadata(self):
        pb = fixture()
        pb.obs['主体 ~ + [condition] 雪 '] = pb.obs.pop('donor').map(
            {f'd{i}': f'condition[treated] ~ unit[雪{i}]' for i in range(4)})
        pb.obs['条件~ unit[]'] = pd.Categorical(pb.obs.pop('condition').map(
            {'control': '参照~[雪]', 'treated': '比较+[]'}),
            categories=['unused', '比较+[]', '参照~[雪]'], ordered=True)
        pb.obs['nested'] = [{'a': [1, {'b': 2}]} for _ in range(8)]
        pb.obs['nullable'] = pd.array([1, None] * 4, dtype='Int64')
        pb.var['nested'] = [{'x': [3]} for _ in range(100)]
        pb.uns['user'] = {'nested': [1, {'keep': True}]}
        before = pb.copy()
        result = run(pb, condition='条件~ unit[]', biological_unit='主体 ~ + [condition] 雪 ',
                     reference='参照~[雪]', contrast='比较+[]')
        np.testing.assert_allclose(result[STATS], self.result[STATS], equal_nan=True)
        pd.testing.assert_frame_equal(pb.obs, before.obs)
        pd.testing.assert_frame_equal(pb.var, before.var)
        self.assertEqual(pb.uns, before.uns)

    def test_two_pairs_fit(self):
        result = run(self.pb[[0, 1, 4, 5]])
        self.assertEqual(result.attrs['n_pairs'], 2)
        self.assertTrue(result.base_mean.iloc[2:].notna().all())

    def test_backend_failure_identity_and_unchanged(self):
        pb = fixture()
        pb.uns['user'] = {'nested': [1, 2]}
        before = pb.copy()
        error = RuntimeError('backend failure')
        with patch('sctidy._vendor.deseq2.deseq2_wald', side_effect=error):
            with patch.object(ad.AnnData, 'copy', side_effect=AssertionError('whole copy')):
                with self.assertRaises(RuntimeError) as caught:
                    run(pb)
        self.assertIs(caught.exception, error)
        np.testing.assert_array_equal(pb.X, before.X)
        pd.testing.assert_frame_equal(pb.obs, before.obs)
        self.assertEqual(pb.uns, before.uns)


if __name__ == '__main__':
    unittest.main()
