"""Synthetic AUCell contract tests on the native pySCENIC/ctxcore port.

Numerical parity with the original pySCENIC package is covered by
tests/regulon/test_regulon_native_oracle.py (subprocess oracle).
"""
import random
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from sctidy.regulon.inference import run_pyscenic_aucell


def fixture():
    x = pd.DataFrame([np.arange(100, 0, -1), np.arange(1, 101), np.ones(100)],
                     index=pd.Index(['NA', '001', '细胞'], name='barcode'),
                     columns=pd.Index([f'g{i}' for i in range(100)], name='gene'))
    r = pd.DataFrame({'regulon': ['TF(+)'] * 5, 'tf': ['TF'] * 5,
                      'target': [f'g{i}' for i in range(5)], 'weight': [1., 2., 1., 1., 1.]})
    return x, r


class Guards(unittest.TestCase):
    def call(self, x=None, r=None, **kw):
        a, b = fixture()
        return run_pyscenic_aucell(a if x is None else x, b if r is None else r,
                                   expression_scale=kw.pop('expression_scale', 'counts'), **kw)

    def test_parameters(self):
        for key, values in {'num_workers': [True, np.bool_(True), 0, 2, 1.0],
                            'random_seed': [True, -1, 2**32, 1.5, None],
                            'auc_threshold': [True, 0, -1, np.nan, np.inf, 1.1, '0.05'],
                            'noweights': [1, 'yes', None], 'normalize': [0, None],
                            'expression_scale': ['log', None, 1]}.items():
            for value in values:
                with self.subTest(key=key, value=value), self.assertRaises((TypeError, ValueError)):
                    self.call(**{key: value})

    def test_expression_types(self):
        x, _ = fixture()
        for dtype in [bool, object, complex, 'Int64', 'Float64', pd.SparseDtype(float)]:
            with self.subTest(dtype=str(dtype)), self.assertRaises(TypeError):
                self.call(x=x.astype(dtype))
        for obj in [[], np.ones((3, 100)), 'path']:
            with self.assertRaises(TypeError):
                self.call(x=obj)
        for empty in [x.iloc[:0], x.iloc[:, :0]]:
            with self.assertRaises(ValueError):
                self.call(x=empty)

    def test_expression_values(self):
        for value in [-1, .5, np.nan, np.inf]:
            x, _ = fixture()
            x.iloc[0, 0] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.call(x=x)

    def test_axes(self):
        for axis in [0, 1]:
            for bad in [None, np.nan, 1, '', '   ', 'g1' if axis else '001']:
                x, _ = fixture()
                ids = list(x.axes[axis]); ids[0] = bad
                x = x.set_axis(ids, axis=axis)
                with self.subTest(axis=axis, bad=bad), self.assertRaises(ValueError):
                    self.call(x=x)

    def test_membership_layout(self):
        _, r = fixture()
        for bad in [r.assign(context='x'), r.assign(motif_id='x'), r.assign(source_row=1),
                    r.assign(target_position=0), r.drop(columns='weight'), r.iloc[:0],
                    pd.DataFrame([[1]*4], columns=['regulon', 'tf', 'target', 'target'])]:
            with self.assertRaises(ValueError):
                self.call(r=bad)
        for bad in ['file', {}, []]:
            with self.assertRaises(TypeError):
                self.call(r=bad)

    def test_membership_ids_edges_tf(self):
        _, r = fixture()
        for col in ['regulon', 'tf', 'target']:
            for bad in [None, 1, '', ' ']:
                b = r.copy(); b[col] = b[col].astype(object); b.loc[0, col] = bad
                with self.assertRaises(ValueError):
                    self.call(r=b)
        b = pd.concat([r, r.iloc[:1]])
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            self.call(r=b)
        b = r.copy(); b.loc[0, 'tf'] = 'other'
        with self.assertRaisesRegex(ValueError, 'one TF'):
            self.call(r=b)

    def test_weights(self):
        _, r = fixture()
        for dtype in [bool, object, complex, 'Float64', pd.SparseDtype(float)]:
            b = r.copy(); b['weight'] = b.weight.astype(dtype)
            with self.assertRaises(TypeError):
                self.call(r=b, noweights=True)
        for value in [-1, np.nan, np.inf]:
            b = r.copy(); b.loc[0, 'weight'] = value
            with self.assertRaises(ValueError):
                self.call(r=b, noweights=True)
        for values in [[0.]*5, [1e308]*5]:
            b = r.copy(); b['weight'] = values
            with self.assertRaisesRegex(ValueError, 'total weight'):
                self.call(r=b)

    def test_exact_ids_no_aliases(self):
        x, r = fixture()
        for target in ['G0', 'g0.1', ' g0', 'g0 ']:
            b = r.iloc[:1].copy(); b['target'] = target
            with self.assertRaisesRegex(ValueError, 'coverage'):
                self.call(x=x, r=b)

    def test_coverage_and_positive_matched(self):
        _, r = fixture()
        b = r.copy(); b.loc[:1, 'target'] = ['absent1', 'absent2']
        with self.assertRaisesRegex(ValueError, 'coverage'):
            self.call(r=b)
        b = r.copy(); b.loc[4, 'target'] = 'absent'; b['weight'] = [0., 0., 0., 0., 1.]
        with self.assertRaisesRegex(ValueError, 'positive matched'):
            self.call(r=b, noweights=True)

    def test_no_legacy_backend_imports(self):
        import builtins
        original = builtins.__import__
        def missing(name, *args, **kwargs):
            if name.split('.')[0] in ('pyscenic', 'ctxcore', 'dask', 'distributed', 'arboreto', 'loompy'):
                raise ImportError('deliberate missing legacy dependency')
            return original(name, *args, **kwargs)
        with patch('builtins.__import__', side_effect=missing):
            np.testing.assert_allclose(self.call().iloc[:, 0], [13/30, 0, 0])


class Native(Guards):
    def test_native_oracle(self):
        from sctidy.regulon._pyscenic_native import aucell
        from sctidy.regulon._ctxcore_native import Regulon
        x, r = fixture()
        s = Regulon(name='TF(+)', transcription_factor='TF', gene2weight=dict(zip(r.target, r.weight)))
        for unweighted, normalized, expected in [(False, False, [13/30, 0, 0]),
                                                 (True, False, [2/5, 0, 0]),
                                                 (False, True, [1, 0, 0])]:
            actual = self.call(noweights=unweighted, normalize=normalized)
            direct = aucell(x, [s], auc_threshold=.05, noweights=unweighted,
                            normalize=normalized, seed=42)
            np.testing.assert_allclose(actual.to_numpy(), direct.loc[x.index, ['TF(+)']].to_numpy())
            np.testing.assert_allclose(actual.iloc[:, 0], expected)
            self.assertEqual(actual.index.name, 'barcode')
            self.assertEqual(actual.dtypes.iloc[0], np.dtype('float64'))
            pd.testing.assert_frame_equal(actual, self.call(noweights=unweighted, normalize=normalized))

    def test_signed_order_and_axis_validation(self):
        import sctidy.regulon._pyscenic_native as backend
        x, r = fixture()
        neg = r.copy(); neg['regulon'] = 'TF_extended(-)'; neg['target'] = [f'g{i}' for i in range(95, 100)]
        r = pd.concat([neg, r], ignore_index=True)
        expected = self.call(r=r)
        self.assertEqual(expected.columns.tolist(), ['TF_extended(-)', 'TF(+)'])
        native = backend.aucell
        from sctidy.regulon._ctxcore_native import Regulon
        signatures = [Regulon(name=name, transcription_factor=g.tf.iloc[0],
                              gene2weight=dict(zip(g.target, g.weight)))
                      for name, g in r.groupby('regulon', sort=False)]
        direct = native(x, signatures, auc_threshold=.05, noweights=False,
                        normalize=False, seed=42)
        np.testing.assert_allclose(expected.to_numpy(), direct.loc[x.index, expected.columns].to_numpy())
        def reversed_backend(*args, **kw):
            return native(*args, **kw).iloc[::-1, ::-1]
        with patch.object(backend, 'aucell', side_effect=reversed_backend):
            pd.testing.assert_frame_equal(self.call(r=r), expected)
        for kind in ['duplicate_cell', 'duplicate_regulon', 'wrong_cell', 'wrong_regulon', 'nan']:
            def invalid(*args, **kwargs):
                out = expected.copy()
                if kind == 'duplicate_cell': out.index = ['NA', 'NA', '细胞']
                if kind == 'duplicate_regulon': out.columns = ['TF(+)', 'TF(+)']
                if kind == 'wrong_cell': out.index = ['x', '001', '细胞']
                if kind == 'wrong_regulon': out.columns = ['x', 'TF(+)']
                if kind == 'nan': out.iloc[0, 0] = np.nan
                return out
            with self.subTest(kind=kind), patch.object(backend, 'aucell', side_effect=invalid):
                with self.assertRaises(ValueError): self.call(r=r)

    def test_backend_detachment_and_literal_ids(self):
        import sctidy.regulon._pyscenic_native as backend
        x, r = fixture()
        x.columns = ['NA', '001', '基因', ' gene ', 'g4'] + list(x.columns[5:])
        r['target'] = list(x.columns[:5]); r['tf'] = '转录因子'; r['regulon'] = 'NA_extended(-)'
        result = self.call(x=x, r=r)
        self.assertEqual(result.columns.tolist(), ['NA_extended(-)'])
        original = backend.aucell
        holder = []
        def capture(*args, **kwargs):
            out = original(*args, **kwargs)
            out.attrs['unexpected'] = 'not propagated'
            holder.append(out)
            return out
        with patch.object(backend, 'aucell', side_effect=capture):
            result = self.call(x=x, r=r[['weight', 'target', 'tf', 'regulon']])
        before = result.to_numpy().copy()
        holder[0].iloc[:, :] = -999
        np.testing.assert_array_equal(result.to_numpy(), before)
        self.assertNotIn('unexpected', result.attrs)

    def test_coverage_eighty_native(self):
        from sctidy.regulon._pyscenic_native import aucell
        from sctidy.regulon._ctxcore_native import Regulon
        x, r = fixture(); r.loc[4, 'target'] = 'absent'
        with self.assertWarnsRegex(UserWarning, '4/5'):
            actual = self.call(r=r)
        s = Regulon(name='TF(+)', transcription_factor='TF', gene2weight=dict(zip(r.target, r.weight)))
        direct = aucell(x, [s], seed=42)
        np.testing.assert_allclose(actual.to_numpy(), direct.loc[x.index].to_numpy())
        self.assertEqual(actual.attrs['coverage'][0]['fraction'], .8)

    def test_seed_ties_and_rng(self):
        from sctidy.regulon._pyscenic_native import create_rankings
        import sctidy.regulon._pyscenic_native as backend
        x, _ = fixture()
        before_py, before_np = random.getstate(), np.random.get_state()
        native = backend.aucell
        with patch.object(backend, 'aucell', wraps=native) as spy:
            self.call(random_seed=np.int64(43), noweights=np.bool_(False), normalize=np.bool_(False))
            self.assertEqual(spy.call_args.kwargs['seed'], 43)
        self.assertEqual(before_py, random.getstate())
        now = np.random.get_state()
        self.assertEqual(before_np[0], now[0]); np.testing.assert_array_equal(before_np[1], now[1])
        self.assertEqual(before_np[2:], now[2:])
        pd.testing.assert_frame_equal(create_rankings(x, seed=42), create_rankings(x, seed=42))
        self.assertFalse(create_rankings(x, seed=42).loc['细胞'].equals(create_rankings(x, seed=43).loc['细胞']))
        self.call(random_seed=0); self.call(random_seed=2**32-1)

    def test_small_cutoffs_native(self):
        from sctidy.regulon._ctxcore_native import derive_rank_cutoff
        x, r = fixture()
        for n, fraction in [(1, .05), (100, .001), (100, 1.)]:
            with self.assertRaises(AssertionError): derive_rank_cutoff(fraction, n)
            b = r.iloc[:1].copy()
            with self.assertRaisesRegex(ValueError, 'rank cutoff'):
                self.call(x=x.iloc[:, :n], r=b, auc_threshold=fraction)
        self.assertEqual(derive_rank_cutoff(.01, 100), 0)
        np.testing.assert_array_equal(self.call(auc_threshold=.01).to_numpy(), 0.)

    def test_normalized_float_zero_weights_and_nonfinite(self):
        x, r = fixture()
        self.call(x=x / 3, expression_scale='normalized')
        r.loc[4, 'weight'] = 0.
        self.call(r=r)
        x.iloc[0] = np.arange(1, 101); x.iloc[2] = np.arange(1, 101)
        out = self.call(x=x)
        np.testing.assert_array_equal(out.to_numpy(), 0.)
        with self.assertRaisesRegex(ValueError, 'nonfinite'):
            self.call(x=x, normalize=True)

    def test_detachment_attrs_and_errors(self):
        class NoCopy:
            def __deepcopy__(self, memo): raise RuntimeError('must not deepcopy arbitrary attrs')
        x, r = fixture(); original = x.to_numpy().copy(); orig_r = r.to_numpy().copy()
        x.attrs['opaque'] = NoCopy(); r.attrs['opaque'] = NoCopy()
        out = self.call(x=x, r=r)
        self.assertEqual(set(out.attrs), {'parameters', 'coverage'})
        out.iloc[0, 0] = -99
        np.testing.assert_array_equal(x.to_numpy(), original)
        np.testing.assert_array_equal(r.to_numpy(), orig_r)
        py, state = random.getstate(), np.random.get_state()
        with self.assertRaises(ValueError): self.call(x=x, r=r, auc_threshold=1.)
        self.assertEqual(py, random.getstate()); np.testing.assert_array_equal(state[1], np.random.get_state()[1])


if __name__ == '__main__':
    unittest.main()
