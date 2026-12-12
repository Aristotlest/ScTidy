"""Synthetic, optional-stack tests for glimpse (prints; returns its input)."""
import contextlib
import datetime
import importlib
import io
import os
from pathlib import Path
import subprocess
import sys
import textwrap
import types
import unicodedata
import unittest
from unittest.mock import patch

from sctidy.core.object_display import glimpse, peek


def optional(name):
    try:
        return importlib.import_module(name)
    except ImportError:
        return None


np = optional('numpy')
pd = optional('pandas')
sparse = optional('scipy.sparse')
ad = optional('anndata')


class DisplayTests(unittest.TestCase):
    def capture(self, obj, **kwargs):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            result = glimpse(obj, **kwargs)
        self.assertIs(result, obj)          # glimpse returns its input, so it can sit in a chain
        text = output.getvalue()
        self.assertTrue(text.endswith('\n'))
        self.assertTrue(all(len(line) <= kwargs.get('width', 100) for line in text.splitlines()))
        return text

    def test_builtin_nested_cycle_and_limits(self):
        cycle = [0, None]
        cycle.append(cycle)
        text = self.capture(cycle)
        self.assertIn('<cycle>', text)
        self.assertIn('0, None', text)
        for obj in ({'nested': [cycle]}, (1, 2, 3), {1, 2}, frozenset({1}),
                    range(1000000), 'x\n\x1b' * 10000, b'x' * 10000,
                    0, False, None, 1.25, 2j, 1 << 100000,
                    datetime.datetime(2026, 1, 2), datetime.date(2026, 1, 2),
                    datetime.time(1, 2), datetime.timedelta(days=3)):
            self.capture(obj, width=40, max_items=2)
        self.assertNotIn('999', self.capture(list(range(1000)), max_items=2))
        deep = [[[[[[[0]]]]]]]
        self.assertIn('<list len=1>', self.capture(deep))
        self.assertLess(len(self.capture(['x' * 100000] * 10000, width=40)), 200)

    def test_unknown_never_invokes_user_behavior(self):
        class Hostile:
            def __repr__(self):
                raise AssertionError('repr')

            def __iter__(self):
                raise AssertionError('iter')

            @property
            def __class__(self):
                raise AssertionError('property')

            @property
            def shape(self):
                raise AssertionError('shape')

        obj = Hostile()
        # The qualified name includes the test module path; widen so it is not truncated.
        self.assertIn('Hostile', self.capture(obj, width=200))
        self.capture([obj, {'payload': obj}])

    def test_iterators_not_consumed(self):
        for iterator in (iter([1, 2]), (x for x in [1, 2]), iter(range(2)),
                         iter({'a': 1}), map(str, [1, 2])):
            before = self.capture(iterator)
            self.assertNotIn('value=[', before)
            self.assertIn(next(iterator), (1, 0, 'a', '1'))
        generator = (i for i in range(3))
        self.capture(generator)
        self.assertEqual(list(generator), [0, 1, 2])

    def test_functions_have_real_names_and_signatures(self):
        class BadDefault:
            def __repr__(self):
                raise AssertionError('default repr')

        def sample(x, /, y=BadDefault(), *, flag=True):
            pass

        text = self.capture(sample, width=200)
        self.assertIn('sample', text)
        self.assertIn('x:POSITIONAL_ONLY', text)
        self.assertIn('flag:KEYWORD_ONLY=True', text)
        text = self.capture(len)
        self.assertIn('builtins.len', text)
        self.assertIn('obj:POSITIONAL_ONLY', text)
        self.assertIn('signature unavailable', self.capture(sys.getsizeof))

    def test_arguments(self):
        for name in ('max_items', 'max_columns', 'width'):
            for value in (True, False, 1.5, '5', None):
                with self.subTest(name=name, value=value), self.assertRaises(TypeError):
                    glimpse(None, **{name: value})
            for value in (0, -1):
                with self.assertRaises(ValueError):
                    glimpse(None, **{name: value})
        with self.assertRaises(ValueError):
            glimpse(None, width=39)
        with self.assertRaises(TypeError):
            glimpse(None, 5)

    def test_fresh_stdlib_only_with_scientific_imports_blocked(self):
        code = textwrap.dedent('''
            import builtins, contextlib, io, sys
            original = builtins.__import__
            def blocked(name, *args, **kwargs):
                if name.split('.')[0] in {'numpy', 'pandas', 'scipy', 'anndata'}:
                    raise AssertionError('scientific import: ' + name)
                return original(name, *args, **kwargs)
            builtins.__import__ = blocked
            from sctidy.core.object_display import glimpse
            stream = io.StringIO()
            with contextlib.redirect_stdout(stream):
                value = {'a': [0, None, 'text']}
                assert glimpse(value) is value
                glimpse(len)
                glimpse(iter([1, 2]))
            assert '0, None' in stream.getvalue()
            assert not {'numpy', 'pandas', 'scipy', 'anndata'} & sys.modules.keys()
        ''')
        completed = subprocess.run([sys.executable, '-S', '-c', code],
                                   cwd=Path(__file__).resolve().parents[2],
                                   env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'},
                                   capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)

    @unittest.skipIf(pd is None, 'pandas unavailable')
    def test_pandas_dtypes_values_and_invariance(self):
        frame = pd.DataFrame({'nullable': pd.array([0, None, 2], dtype='Int64'),
                              'category': pd.Categorical(['a', None, 'b'],
                                                         categories=['b', 'a', 'unused'], ordered=True),
                              'object': pd.Series([None, 0, {'a': 1}], dtype=object)})
        before = frame.copy(deep=True)
        options = {key: pd.get_option(key) for key in
                   ('display.max_rows', 'display.max_columns', 'display.width', 'display.max_colwidth')}
        numpy_options = np.get_printoptions().copy()
        text = self.capture(frame, width=180)
        for part in ('shape=(3, 3)', "'nullable' dtype=Int64", 'category ordered=True',
                     "categories=['b', 'a', 'unused']", "'object' dtype=object", '<NA>', 'None, 0'):
            self.assertIn(part, text)
        pd.testing.assert_frame_equal(frame, before)
        self.assertEqual(options, {key: pd.get_option(key) for key in options})
        self.assertEqual(numpy_options, np.get_printoptions())
        for obj in (frame.nullable, frame.category.array, pd.Index([0, None], dtype='Int64'),
                    pd.array([True, None], dtype='boolean'), pd.array(['x', None], dtype='string'),
                    pd.Categorical([], categories=['a'], ordered=True),
                    pd.DatetimeIndex(['2026-01-01', None])):
            text = self.capture(obj)
            self.assertIn('dtype=', text)
        self.assertIn('ordered=True', self.capture(frame.category))

    @unittest.skipIf(pd is None, 'pandas unavailable')
    def test_empty_duplicate_multiindex_and_column_limits(self):
        for frame in (pd.DataFrame(), pd.DataFrame(columns=['a', 'b']),
                      pd.DataFrame(index=[1, 2])):
            self.assertIn('shape=' + str(frame.shape), self.capture(frame))
        frame = pd.DataFrame([[1, 'a']], columns=['dup', 'dup'])
        text = self.capture(frame)
        self.assertIn("[0] 'dup' dtype=int", text)
        self.assertIn("[1] 'dup' dtype=", text)
        columns = pd.MultiIndex.from_tuples([('a', 1), ('b', 2)])
        frame.columns = columns
        frame.index = pd.MultiIndex.from_tuples([('row', 1)])
        self.assertIn('MultiIndex', self.capture(frame))
        self.assertIn("('a',", self.capture(frame))
        self.assertIn('level[0] dtype=', self.capture(columns))
        limited = self.capture(pd.DataFrame([range(100)]), max_columns=2)
        self.assertIn('columns omitted', limited)
        self.assertNotIn('[2]', limited)
        self.assertLessEqual(len(limited.splitlines()), 8)

    @unittest.skipIf(np is None, 'numpy unavailable')
    def test_ndarray_coordinates_mask_and_invariance(self):
        class NoFlatten(np.ndarray):
            def ravel(self, *args, **kwargs):
                raise AssertionError('ravel')

            def flatten(self, *args, **kwargs):
                raise AssertionError('flatten')

            def __repr__(self):
                raise AssertionError('whole repr')

        for array in (np.array(0), np.arange(240).reshape(4, 6, 10)[:, ::2, ::3],
                      np.empty((0, 3)), np.arange(10000).view(NoFlatten),
                      np.array(['x' * 10000]), np.array([{'a': 0}, None], dtype=object)):
            before = array.copy()
            options = np.get_printoptions().copy()
            text = self.capture(array, width=60, max_items=3)
            self.assertIn('shape=' + str(array.shape), text)
            self.assertIn('dtype=', text)
            np.testing.assert_array_equal(np.asarray(array), np.asarray(before))
            self.assertEqual(options, np.get_printoptions())
            self.assertLess(len(text), 250)
        masked = np.ma.array([0, 1, 2], mask=[False, True, False])
        self.assertIn('<masked>', self.capture(masked))
        self.assertIn('0', self.capture(masked))
        self.assertIn('shape=()', self.capture(np.ma.array(1, mask=True)))

    @unittest.skipIf(sparse is None, 'scipy unavailable')
    def test_sparse_never_densifies_or_reprs(self):
        variants = [sparse.csr_matrix, sparse.coo_matrix]
        if hasattr(sparse, 'csr_array'):
            variants.extend([sparse.csr_array, sparse.coo_array])
        for constructor in variants:
            obj = constructor(([0, 2], ([0, 1], [1, 0])), shape=(10000, 20000))
            with patch.object(constructor, 'toarray', side_effect=AssertionError('dense')), \
                 patch.object(constructor, 'todense', side_effect=AssertionError('dense')), \
                 patch.object(constructor, '__repr__', side_effect=AssertionError('repr')):
                text = self.capture(obj)
            self.assertIn('shape=(10000, 20000)', text)
            self.assertIn('nnz=2', text)
            self.assertIn('format=' + obj.format, text)
            self.assertLessEqual(len(text.splitlines()), 3)

    @unittest.skipIf(pd is None, 'pandas needed for synthetic AnnData metadata')
    def test_fake_backed_anndata_never_accesses_data(self):
        # A minimal stand-in for the already-loaded AnnData class; no custom container.
        class FakeAnnData:
            n_obs, n_vars, shape, isbacked, is_view = 3, 2, (3, 2), True, False
            obs = pd.DataFrame({'group': pd.Categorical(['a', 'b', 'a'])})
            var = pd.DataFrame({'id': ['x', 'y']})
            layers = {'counts': object()}
            obsm = {'X_umap': object()}

            @property
            def X(self):
                raise AssertionError('X accessed')

            @property
            def raw(self):
                raise AssertionError('raw accessed')

        fake_module = types.ModuleType('anndata')
        fake_module.AnnData = FakeAnnData
        with patch.dict(sys.modules, {'anndata': fake_module}):
            text = self.capture(FakeAnnData(), width=140)
        for part in ('FakeAnnData', 'n_obs=3 n_vars=2', 'isbacked=True', "'group' dtype=category",
                     "layers keys=['counts']", "obsm keys=['X_umap']"):
            self.assertIn(part, text)
        self.assertNotIn('values=', text)

    @unittest.skipIf(ad is None or np is None, 'AnnData unavailable')
    def test_native_anndata_metadata_only(self):
        obj = ad.AnnData(np.zeros((3, 2)))
        obj.obs['group'] = pd.Categorical(['a', 'b', 'a'])
        obj.layers['counts'] = np.zeros((3, 2))
        obj.obsm['embedding'] = np.zeros((3, 2))
        with patch.object(ad.AnnData, 'X', property(lambda self: (_ for _ in ()).throw(AssertionError('X')))), \
             patch.object(ad.AnnData, 'raw', property(lambda self: (_ for _ in ()).throw(AssertionError('raw')))):
            text = self.capture(obj)
        self.assertIn('anndata', text)
        self.assertIn('n_obs=3 n_vars=2', text)
        self.assertIn("'counts'", text)
        self.assertIn("obsm keys=['embedding']", text)

    @unittest.skipIf(ad is None or np is None, 'AnnData unavailable')
    def test_sctidy_object_is_summarised_through_its_anndata(self):
        from sctidy import sctidy_object
        obj = ad.AnnData(np.zeros((3, 2)))
        obj.obs['group'] = pd.Categorical(['a', 'b', 'a'])
        obj.layers['counts'] = np.zeros((3, 2))
        text = self.capture(sctidy_object(obj))
        self.assertIn('sctidy_object', text.splitlines()[0])
        self.assertIn('n_obs=3 n_vars=2', text)
        self.assertIn("'counts'", text)


def peek_text(obj, **kwargs):
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        assert peek(obj, **kwargs) is obj
    return buffer.getvalue().splitlines()


def cells(line):
    """Cell texts of one table row (box characters stripped)."""
    return [c.strip() for c in line.strip('\u2502').split('\u2506')]


@unittest.skipIf(pd is None or np is None, 'pandas unavailable')
class PeekTests(unittest.TestCase):
    def frame(self):
        return pd.DataFrame({
            'gene': ['TP53', 'EGFR', None] * 5, 'n': np.arange(15),
            'score': np.linspace(0, 1, 15), 'sig': [True, False, True] * 5,
            'kind': pd.Categorical(['a', 'b', 'a'] * 5),
            'stage': pd.Categorical(['x', 'y', 'x'] * 5, ordered=True),
            'cnt': pd.array([1, None, 3] * 5, dtype='Int64'), 'mix': [1, 'x', 2.0] * 5,
            'when': pd.to_datetime(['2020-01-01'] * 15)})

    def test_box_layout_dtype_row_and_no_mutation(self):
        df = self.frame()
        before = df.copy(deep=True)
        lines = peek_text(df, width=200)
        self.assertEqual(lines[0], 'shape: (15, 9)')
        self.assertTrue(lines[1].startswith('\u250c') and lines[-2].startswith('\u2514'))
        self.assertEqual(cells(lines[2]), list(df.columns))
        self.assertEqual(set(cells(lines[3])), {'---'})
        self.assertEqual(cells(lines[4]), ['str', 'int', 'float', 'bool', 'category[str]',
                                           'category[str, ordered]', 'int', 'int | str | float',
                                           'datetime'])
        self.assertTrue(lines[5].startswith('\u255e'))
        self.assertEqual(cells(lines[6])[:3], ['TP53', '0', '0.000000'])
        self.assertEqual(cells(lines[8])[0], 'null')               # None
        self.assertEqual(cells(lines[7])[6], 'null')               # pd.NA in Int64
        self.assertEqual(set(cells(lines[16])), {'\u2026'})        # row ellipsis
        self.assertEqual(lines[-1], '# 5 more rows')
        self.assertEqual(len(lines), 6 + 10 + 1 + 1 + 1)
        self.assertEqual(len({len(line) for line in lines[1:-1]}), 1)   # straight right border
        pd.testing.assert_frame_equal(df, before)
        self.assertEqual(len(peek_text(df, n=3, width=200)), 6 + 3 + 1 + 1 + 1)
        self.assertEqual(len(peek_text(df, n=20, width=200)), 6 + 15 + 1)

    def test_width_limit_series_index_and_empty(self):
        df = self.frame()
        lines = peek_text(df, width=40)
        self.assertTrue(all(len(line) <= 40 for line in lines))
        self.assertEqual(cells(lines[2])[-1], '\u2026')                 # cut-off column marker
        self.assertTrue(lines[-1].startswith('# 5 more columns: kind, stage'))
        self.assertEqual(cells(peek_text(df, max_columns=2, width=200)[2]), ['gene', 'n', '\u2026'])
        series = peek_text(df['score'], n=2)
        self.assertEqual([cells(series[i]) for i in (2, 4)], [['score'], ['float']])
        named = df.set_index(pd.Index([f'cell{i}' for i in range(15)], name='cell_id'))
        table = peek_text(named, n=2, width=200)
        self.assertEqual(cells(table[2])[:2], ['cell_id', 'gene'])
        self.assertEqual(cells(table[6])[0], 'cell0')
        empty = peek_text(df.iloc[:0], width=200)
        self.assertEqual(len(empty), 7)
        self.assertEqual(cells(empty[4])[:2], ['object', 'int'])   # no values to infer a type from

    def test_python_type_names(self):
        import datetime as dt
        df = pd.DataFrame({'i32': np.array([1, 2], dtype='int32'), 'u8': np.array([1, 2], dtype='uint8'),
                           'f32': np.array([1., 2.], dtype='float32'), 'cpl': [1j, 2j],
                           'dur': pd.to_timedelta([1, 2], unit='D'), 'date': [dt.date(2020, 1, 1)] * 2,
                           'nums': pd.Series([1, 2], dtype=object), 'lst': [[1], None],
                           'none': [None, None], 'sdt': pd.array(['a', None], dtype='string'),
                           'icat': pd.Categorical([1, 2])})
        self.assertEqual(cells(peek_text(df, width=300)[4]),
                         ['int', 'int', 'float', 'complex', 'timedelta', 'date', 'int', 'list', 'object',
                          'str', 'category[int]'])

    def test_wide_characters_keep_borders_aligned(self):
        lines = peek_text(pd.DataFrame({'\u6837\u672c': ['\u809d\u764c', 'ok']}))
        widths = {sum(2 if unicodedata.east_asian_width(c) in 'WF' else 1 for c in line)
                  for line in lines[1:]}
        self.assertEqual(len(widths), 1)

    def test_ascii_fallback_for_non_unicode_terminals(self):
        raw = io.BytesIO()
        stream = io.TextIOWrapper(raw, encoding='ascii')
        with contextlib.redirect_stdout(stream):
            peek(self.frame(), n=2)
        stream.flush()
        lines = raw.getvalue().decode('ascii').splitlines()
        self.assertTrue(lines[1].startswith('+-') and lines[2].startswith('| gene'))

    def test_arguments(self):
        for kwargs in ({'n': True}, {'n': 1.0}, {'width': '80'}):
            with self.assertRaises(TypeError):
                peek(self.frame(), **kwargs)
        for kwargs in ({'n': 0}, {'max_columns': 0}, {'width': 39}):
            with self.assertRaises(ValueError):
                peek(self.frame(), **kwargs)
        with self.assertRaisesRegex(TypeError, 'use glimpse'):
            peek([1, 2])


if __name__ == '__main__':
    unittest.main()
