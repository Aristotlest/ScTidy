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
                        'donor': [f'd{i}' for i in range(8)],
                        'batch': ['a', 'b'] * 4, 'age': [20, 21, 24, 28, 23, 30, 26, 22]},
                       index=[f'pb{i}' for i in range(8)])
    return ad.AnnData(values, obs=obs, var=pd.DataFrame(index=[f'g{i:03d}' for i in range(100)]))


def run(pb, **kwargs):
    args = dict(source='X', group='T', condition='condition', biological_unit='donor',
                reference='control', contrast='treated')
    args.update(kwargs)
    return run_pseudobulk_de(pb, **args)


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
                     dict(biological_unit='condition'), dict(categorical_covariates=['donor']),
                     dict(numeric_covariates=['sample_id']), dict(categorical_covariates=['batch'], numeric_covariates=['batch'])]:
            self.bad(**args)

    def test_covariate_missing_or_invalid(self):
        for args in [dict(categorical_covariates=['absent']), dict(numeric_covariates=['absent']),
                     dict(numeric_covariates=['batch']), dict(categorical_covariates='batch')]:
            self.bad(**args)
        self.pb.obs.loc['pb0', 'batch'] = None
        self.bad(categorical_covariates=['batch'])
        self.pb.obs.loc['pb0', 'age'] = np.nan
        self.bad(numeric_covariates=['age'])

    def test_confounded_design(self):
        self.pb.obs['batch'] = self.pb.obs.condition.copy()
        self.bad(categorical_covariates=['batch'])

    def test_saturated_design(self):
        self.pb.obs['batch'] = [f'b{i}' for i in range(7)] + ['b6']
        self.bad(categorical_covariates=['batch'])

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
from tests.stats.test_differential_expression import fixture, run
import sys
result = run(fixture())
assert result.passed_filter.sum() == 98 and 'sctidy._vendor.deseq2' in result.attrs['backend']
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
    def test_native_identical_parameters(self):
        # R DESeq2 1.54.0 with design ~ condition (one two-level factor: the two-group Cook heuristic
        # applies, as on this route) on the genes that pass the count filter.
        obs = self.pb.obs.copy()
        design = check_sample_design(obs, condition='condition', biological_unit='donor', reference='control')['design_matrix']
        self.assertEqual(design.columns.tolist(), ['intercept', 'condition[treated]'])
        self.assertTrue(self.result.attrs['cooks_two_group_heuristic'])
        coldata = pd.DataFrame({'condition': pd.Categorical(obs.condition.to_numpy(), categories=['control', 'treated'])})
        with tempfile.TemporaryDirectory() as tmp:
            want, _ = _deseq2_r.deseq2_r(self.pb.X[:, 2:], [0., 1.], .05, tmp, coldata=coldata,
                                         formula='~ condition')
        _deseq2_r.compare_route('run_pseudobulk_de independent', self.result.loc[2:, STATS], want, .05,
                                rtol=1e-10)

    @unittest.skipUnless(HAS_R, f'R reference Rscript missing: {_paths.RSCRIPT}')
    def test_native_matches_r_formula_with_covariates(self):
        # R DESeq2 1.54.0 with DESeq(design = ~ batch + age + condition): sorted factor levels with the
        # first as baseline and the condition last. The batch levels are listed out of sorted order.
        pb = fixture()
        pb.obs['batch'] = ['b', 'a'] * 4
        with warnings.catch_warnings(record=True):
            result = run(pb, categorical_covariates=['batch'], numeric_covariates=['age'])
        design = pd.DataFrame(**result.attrs['design_matrix'])
        self.assertEqual(design.columns.tolist(), ['intercept', 'cat0[b]', 'num0', 'condition[treated]'])
        self.assertFalse(result.attrs['cooks_two_group_heuristic'])
        coldata = pd.DataFrame({'batch': pb.obs.batch.to_numpy(), 'age': pb.obs.age.to_numpy(dtype=float),
                                'condition': pb.obs.condition.to_numpy()})
        with tempfile.TemporaryDirectory() as tmp:
            want, _ = _deseq2_r.deseq2_r(pb.X[:, 2:], [0., 0., 0., 1.], .05, tmp, coldata=coldata,
                                         formula='~ batch + age + condition')
        _deseq2_r.compare_route('run_pseudobulk_de covariates, R formula', result.loc[2:, STATS], want, .05,
                                rtol=1e-10)

    def test_order_filter_and_schema(self):
        self.assertEqual(self.result.columns.tolist(), ['feature_id'] + STATS + ['passed_filter'])
        self.assertEqual(self.result.feature_id.tolist(), self.pb.var_names.tolist())
        self.assertTrue(self.result.loc[:1, STATS].isna().all().all())
        self.assertEqual(self.result.passed_filter.tolist(), [False] * 2 + [True] * 98)
        self.assertGreater(self.result.loc[2:11, 'log2_fold_change'].median(), 1)

    def test_contrast_reversal(self):
        reverse = run(self.pb, reference='treated', contrast='control')
        np.testing.assert_allclose(reverse.log2_fold_change, -self.result.log2_fold_change, rtol=1e-4, atol=1e-4, equal_nan=True)

    def test_csr_layer_view_unchanged(self):
        pb = fixture()
        pb.layers['counts'] = sparse.csr_matrix(pb.X)
        before = pb.copy()
        with patch.object(ad.AnnData, 'copy', side_effect=AssertionError('whole copy')):
            result = run(pb[:], source='layer:counts')
        np.testing.assert_allclose(result[STATS], self.result[STATS], equal_nan=True)
        np.testing.assert_array_equal(pb.X, before.X)
        np.testing.assert_array_equal(pb.layers['counts'].data, before.layers['counts'].data)
        pd.testing.assert_frame_equal(pb.obs, before.obs)
        self.assertEqual(dict(pb.uns), {})

    def test_raw_different_axis(self):
        full = fixture()
        full.raw = full.copy()
        pb = full[:, 10:].copy()
        result = run(pb, source='raw')
        self.assertEqual(result.feature_id.tolist(), full.raw.var_names.tolist())
        np.testing.assert_allclose(result[STATS], self.result[STATS], equal_nan=True)

    def test_other_group_nan_ignored(self):
        pb = fixture()
        extra = fixture()
        extra.obs_names = [f'other{i}' for i in range(8)]
        extra.obs['group'] = 'other'
        extra.X = np.full(extra.shape, np.nan)
        combined = ad.concat([pb, extra])
        result = run(combined)
        np.testing.assert_allclose(result[STATS], self.result[STATS], equal_nan=True)
        self.assertTrue(np.isnan(combined.X[8:]).all())

    def test_covariates_and_special_names(self):
        pb = fixture()
        pb.obs['condition weird[]'] = pb.obs.pop('condition')
        pb.obs['intercept'] = pb.obs.pop('age')
        pb.obs['sample_id[]'] = pb.obs.pop('batch')
        result = run(pb, condition='condition weird[]', numeric_covariates=['intercept'],
                     categorical_covariates=['sample_id[]'])
        self.assertEqual(len(result), 100)
        self.assertTrue(result.loc[2:, 'base_mean'].notna().all())

    def test_backend_failure_no_mutation(self):
        pb = fixture()
        before = pb.copy()
        with patch('sctidy._vendor.deseq2.deseq2_wald', side_effect=RuntimeError('backend failure')):
            with self.assertRaisesRegex(RuntimeError, 'backend failure'):
                run(pb)
        np.testing.assert_array_equal(pb.X, before.X)
        pd.testing.assert_frame_equal(pb.obs, before.obs)
        self.assertEqual(dict(pb.uns), {})


class MethodAliasTests(unittest.TestCase):
    """method='pydeseq2' is a deprecated alias of 'deseq2' on both pseudobulk DESeq2 routes."""

    @staticmethod
    def _deprecations(caught):
        return [w for w in caught if issubclass(w.category, FutureWarning) and 'pydeseq2' in str(w.message)]

    def _check(self, call):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            default = call()
            canonical = call(method='deseq2')
        self.assertEqual(self._deprecations(caught), [])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            alias = call(method='pydeseq2')
        deprecations = self._deprecations(caught)
        self.assertEqual(len(deprecations), 1)
        self.assertIn("method='pydeseq2' is deprecated; use method='deseq2'", str(deprecations[0].message))
        self.assertEqual(Path(deprecations[0].filename).name, Path(__file__).name)  # points at the caller
        for other in (default, alias):
            pd.testing.assert_frame_equal(other, canonical, check_exact=True)
            self.assertEqual(other[STATS].to_numpy().tobytes(), canonical[STATS].to_numpy().tobytes())
            self.assertEqual(other.attrs, canonical.attrs)
        self.assertEqual(alias.attrs['method'], 'deseq2')

    def test_run_pseudobulk_de_alias(self):
        pb = fixture()
        self._check(lambda **kw: run(pb, **kw))

    def test_run_pseudobulk_design_de_alias(self):
        from sctidy.stats.pseudobulk_design import build_pseudobulk_design, run_pseudobulk_design_de
        pb = fixture()
        design = build_pseudobulk_design(pb.obs, condition='condition', biological_unit='donor',
                                         design_mode='independent',
                                         categorical_references={'condition': 'control'})['design_matrix']
        self.assertEqual(design.columns.tolist(), ['intercept', 'c0_0'])   # c0_0: condition treated vs control
        contrast = pd.Series({'intercept': 0.0, 'c0_0': 1.0})
        self._check(lambda **kw: run_pseudobulk_design_de(
            pb, source='X', group='T', condition='condition', biological_unit='donor',
            design_mode='independent', design=design, contrast=contrast, **kw))

    def test_alias_with_robust_still_rejected(self):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', FutureWarning)
            with self.assertRaisesRegex(ValueError, "robust=True requires method='edger_qlf'"):
                run(fixture(), method='pydeseq2', robust=True)
        with self.assertRaisesRegex(ValueError, r"method must be one of \('deseq2', 'edger_qlf'\)"):
            run(fixture(), method='DESeq2')

    def test_history_and_methods_text_record_canonical(self):
        from sctidy.core.history import clear_session_history, methods_text, session_history
        pb = fixture()
        clear_session_history()
        try:
            with warnings.catch_warnings(record=True):
                warnings.simplefilter('always')
                run(pb, method='pydeseq2')
                run(pb, method='deseq2')
            rows = session_history()
            self.assertEqual(rows['function'].tolist(), ['run_pseudobulk_de'] * 2)
            for _, row in rows.iterrows():   # session_history decodes the JSON columns
                self.assertNotIn('method', row['params'])
                self.assertEqual(row['defaults']['method'], 'deseq2')
            self.assertEqual(rows['params'].iloc[0], rows['params'].iloc[1])
            text = methods_text(session=True)
            self.assertIn("method='deseq2'", text)
            self.assertNotIn('pydeseq2', text.lower())
        finally:
            clear_session_history()


if __name__ == '__main__':
    unittest.main()
