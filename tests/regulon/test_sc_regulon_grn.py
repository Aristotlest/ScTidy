"""Bounded synthetic GRN contract tests for the native (Dask-free) arboreto port.

Numerical parity with the original arboreto package is covered by
tests/regulon/test_regulon_native_oracle.py (subprocess oracle).
"""
import os
import random
import threading
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sctidy.regulon.inference import run_pyscenic_grn

INFER = 'sctidy.regulon._grn_native.infer_network'


def fixture():
    rng = np.random.default_rng(20261105)
    a, b = rng.poisson(5, 32), rng.poisson(7, 32)
    return pd.DataFrame({'TF_A': a, 'TF_B': b,
                         'assoc_A': 3*a + rng.poisson(1, 32),
                         'assoc_B': 2*b + rng.poisson(1, 32),
                         'mixed': a+b+rng.poisson(2, 32),
                         'noise': rng.poisson(5, 32),
                         'constant': np.full(32, 3), 'zero': np.zeros(32, dtype=int)},
                        index=[f'synthetic_cell_{i:02d}' for i in range(32)])


def call(x=None, **kw):
    args = dict(tf_names=['TF_A', 'TF_B'], expression_scale='counts')
    args.update(kw)
    return run_pyscenic_grn(fixture() if x is None else x, **args)


def canonical(x):
    return x.sort_values(['importance', 'TF', 'target'], ascending=[False, True, True],
                         kind='stable').reset_index(drop=True)


def same_rng(test, before):
    test.assertEqual(random.getstate(), before[0])
    now = np.random.get_state()
    test.assertEqual(now[0], before[1][0])
    np.testing.assert_array_equal(now[1], before[1][1])
    test.assertEqual(now[2:], before[1][2:])


class Guards(unittest.TestCase):
    def test_parameters(self):
        for kw in [dict(method='rf'), dict(method=None), dict(n_jobs=True),
                   dict(n_jobs=0), dict(n_jobs=-1), dict(n_jobs=1.0), dict(random_seed=True),
                   dict(random_seed=-1), dict(random_seed=2**32), dict(random_seed=1.5),
                   dict(expression_scale=None), dict(expression_scale='log')]:
            with self.subTest(kw=kw), self.assertRaises((ValueError, TypeError)):
                call(**kw)

    def test_tf_ids(self):
        for tfs in ['all', b'TF_A', None, [], ['TF_A', 'TF_A'], [1], [' '],
                    ['tf_a'], ['absent'], ['constant', 'zero']]:
            with self.subTest(tfs=tfs), self.assertRaises((ValueError, TypeError)):
                call(tf_names=tfs)

    def test_shapes_axes(self):
        for x in [np.ones((2, 2)), pd.DataFrame(), fixture().iloc[:1], fixture().iloc[:, :1]]:
            with self.subTest(shape=getattr(x, 'shape', None)), self.assertRaises((ValueError, TypeError)):
                call(x)
        for axis in [0, 1]:
            for kind in ['duplicate', 'blank', 'numeric', 'missing']:
                x = fixture()
                ids = list(x.axes[axis])
                ids[0] = {'duplicate': ids[1], 'blank': ' ', 'numeric': 1, 'missing': None}[kind]
                if axis == 0:
                    x.index = ids
                else:
                    x.columns = ids
                with self.subTest(axis=axis, kind=kind), self.assertRaises(ValueError):
                    call(x)

    def test_original_dtypes(self):
        for dtype in [bool, object, complex, 'Int64', pd.SparseDtype('int64')]:
            with self.subTest(dtype=str(dtype)), self.assertRaises(TypeError):
                call(fixture().astype(dtype))
        for value in [-1, np.inf, np.nan, 0.5]:
            x = fixture().astype(float)
            x.iloc[0, 0] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                call(x)

    def test_no_legacy_backend_imports(self):
        original = __import__
        blocked_names = ('dask', 'distributed', 'arboreto')
        def blocked(name, *a, **k):
            if name.split('.')[0] in blocked_names:
                raise ImportError('deliberately unavailable')
            return original(name, *a, **k)
        with patch('builtins.__import__', side_effect=blocked):
            result = call(fixture()[['TF_A', 'assoc_A', 'noise']], tf_names=['TF_A'])
        self.assertFalse(result.empty)


class Native(unittest.TestCase):
    def test_both_methods_repeat_exactly_restore_rng_and_threads(self):
        x = fixture()
        original = x.copy()
        baseline = {t.ident for t in threading.enumerate()}
        for method in ['grnboost2', 'genie3']:
            before = random.getstate(), np.random.get_state()
            first = call(x, method=method)
            same_rng(self, before)
            self.assertEqual(len(first), 10)
            self.assertEqual(first.importance.dtype, np.dtype('float64'))
            pd.testing.assert_frame_equal(first, canonical(first), check_exact=True)
            second = call(x, method=method)
            pd.testing.assert_frame_equal(first, second, check_exact=True)
            # Only n_jobs=1 is supported in this release.
            with self.assertRaisesRegex(ValueError, 'n_jobs=2: multi-threaded'):
                call(x, method=method, n_jobs=2)
            self.assertEqual(first.attrs['parameters']['n_jobs'], 1)
            self.assertNotIn('dask', first.attrs['versions'])
            pd.testing.assert_frame_equal(x, original, check_exact=True)
        # joblib's reusable loky executor (num_workers > 1) keeps its manager threads alive by design.
        loky = ('ExecutorManagerThread', 'QueueFeederThread')
        self.assertEqual([t for t in threading.enumerate()
                          if t.ident not in baseline and not t.name.startswith(loky)], [])

    def test_missing_constant_generator_normalized(self):
        with self.assertWarnsRegex(UserWarning, 'missing'):
            result = call(tf_names=(v for v in ['TF_A', 'absent']))
        self.assertEqual(result.attrs['tf_counts']['missing'], 1)
        with self.assertWarnsRegex(UserWarning, 'constant'):
            result = call(tf_names=['TF_A', 'constant'])
        self.assertEqual(result.attrs['tf_counts']['constant_excluded'], 1)
        self.assertEqual(set(result.TF), {'TF_A'})
        result = call(fixture().astype(float)/2, expression_scale='normalized')
        self.assertFalse(result.empty)

    def test_native_constant_target_empty(self):
        x = fixture()[['TF_A', 'constant', 'zero']]
        result = call(x, tf_names=['TF_A'])
        self.assertTrue(result.empty)
        self.assertEqual(result.importance.dtype, np.dtype('float64'))
        self.assertIn('empty_reason', result.attrs)

    def test_seed_output_detachment_and_invalid_outputs(self):
        class NoCopy:
            def __deepcopy__(self, memo):
                raise AssertionError('attrs must not be copied')
        x = fixture()
        x.attrs['bad'] = NoCopy()
        edge = (['TF_A'], ['noise'], np.array([0.]))
        for method in ['grnboost2', 'genie3']:
            with patch(INFER, return_value=edge) as backend:
                result = call(x, method=method, random_seed=np.int64(17), n_jobs=1)
                self.assertEqual(backend.call_args.kwargs['seed'], 17)
                self.assertEqual(backend.call_args.kwargs['method'], method)
                self.assertEqual(backend.call_args.kwargs['n_jobs'], 1)
                self.assertFalse(np.shares_memory(backend.call_args.args[0], x.values))
                self.assertEqual(result.importance.iloc[0], 0.)
                result.iloc[0, 2] = 4.
                self.assertEqual(edge[2][0], 0.)
        invalid = [(['TF_A'], ['noise'], np.array([-1.])), (['TF_A'], ['noise'], np.array([np.inf])),
                   (['absent'], ['noise'], np.array([1.])), (['TF_A'], ['absent'], np.array([1.])),
                   (['TF_A'], ['TF_A'], np.array([1.])), ([1], ['noise'], np.array([1.])),
                   (['TF_A', 'TF_A'], ['noise', 'noise'], np.array([1., 2.]))]
        for value in invalid:
            with self.subTest(value=value), patch(INFER, return_value=value), self.assertRaises((TypeError, ValueError)):
                call()

    def test_failure_restores_rng(self):
        before = random.getstate(), np.random.get_state()
        def fail(*a, **kw):
            random.random()
            np.random.random()
            raise ValueError('native sentinel')
        with patch(INFER, side_effect=fail), self.assertRaises(RuntimeError) as caught:
            call()
        self.assertIsInstance(caught.exception.__cause__, ValueError)
        same_rng(self, before)

    def test_call_does_not_mutate_env(self):
        old_env = dict(os.environ)
        call()
        self.assertEqual(dict(os.environ), old_env)


if __name__ == '__main__':
    unittest.main()
