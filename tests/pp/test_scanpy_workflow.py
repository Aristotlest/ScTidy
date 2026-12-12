"""Only synthetic data. Real Scanpy calls; no fallback for LOESS failures."""
import copy
import importlib.util
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import anndata as ad
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
from scipy import sparse

from sctidy.pp.scanpy_workflow import normalize_log1p, select_highly_variable, HVG_COLUMNS

HAS_SCANPY = importlib.util.find_spec('scanpy') is not None


def fixture(dense=False, large=False):
    rng = np.random.default_rng(841)
    shape = (160, 360) if large else (9, 13)
    rates = np.exp(rng.uniform(-1.8, 2.6, shape[1]))
    counts = rng.poisson(rates[None, :] * rng.uniform(.5, 2, (shape[0], 1)))
    matrix = counts if dense else sparse.csr_matrix(counts)
    a = ad.AnnData(matrix.copy(),
                   obs=pd.DataFrame(index=[f'c{i}' for i in range(shape[0])]),
                   var=pd.DataFrame(index=[f'g{i}' for i in range(shape[1])]))
    a.layers['counts'] = matrix.copy()
    a.var['mito_declared'] = pd.array(np.arange(shape[1]) % 4 == 0, dtype='boolean')
    a.obs['batch'] = pd.Categorical(['a', 'b'] * (shape[0] // 2) + ['a'] * (shape[0] % 2),
                                    categories=['unused', 'b', 'a'], ordered=True)
    a.obs['nullable'] = pd.array([None] + list(range(1, shape[0])), dtype='Int64')
    a.obs['nested'] = [{'v': [i]} for i in range(shape[0])]
    a.var['nested'] = [{'v': [i]} for i in range(shape[1])]
    a.obsm['rep'] = np.ones((a.n_obs, 2))
    a.obsp['graph'] = sparse.eye(a.n_obs, format='csr')
    a.uns['sctidy'] = {'pseudobulk': {'keep': [1]}, 'unknown': {'x': [2]}}
    a.uns['other'] = {'nested': [1]}
    a.raw = a.copy()
    return a


def matrix_equal(t, x, y):
    if sparse.issparse(x):
        t.assertEqual(type(x), type(y))
        for key in ('data', 'indices', 'indptr'):
            t.assertEqual(getattr(x, key).dtype, getattr(y, key).dtype)
            t.assertEqual(getattr(x, key).tobytes(), getattr(y, key).tobytes())
    else:
        np.testing.assert_array_equal(x, y)


def unchanged(t, a, b):
    assert_frame_equal(a.obs, b.obs)
    assert_frame_equal(a.var, b.var)
    t.assertEqual(a.uns, b.uns)
    matrix_equal(t, a.X, b.X)
    t.assertEqual(set(a.layers), set(b.layers))
    for key in a.layers:
        matrix_equal(t, a.layers[key], b.layers[key])
    if a.raw is not None:
        matrix_equal(t, a.raw.X, b.raw.X)
        assert_frame_equal(a.raw.var, b.raw.var)
    np.testing.assert_array_equal(a.obsm['rep'], b.obsm['rep'])
    matrix_equal(t, a.obsp['graph'], b.obsp['graph'])


@unittest.skipUnless(HAS_SCANPY, 'Scanpy not available')
class ScanpyWorkflowTests(unittest.TestCase):
    def setUp(self):
        import scanpy as sc
        self.sc = sc

    def normalize_log1p_inplace(self, a, **kwargs):
        kwargs.setdefault('inplace', True)
        return normalize_log1p(a, **kwargs)

    def rejected(self, a, function, **kwargs):
        before = copy.deepcopy(a)
        with self.assertRaises((ValueError, TypeError, ImportError)):
            function(a, **kwargs)
        unchanged(self, a, before)

    def hvg_inplace(self, a, **kwargs):
        options = dict(source='layer:counts', route='seurat', n_top_genes=45)
        options.update(kwargs)
        return select_highly_variable(a, inplace=True, **options)

    def test_all_workflow_defaults_copy_and_explicit_inplace(self):
        cases = [
            (normalize_log1p, dict(source='layer:counts'), 'layers', 'lognorm'),
            (select_highly_variable,
             dict(source='layer:counts', route='seurat', n_top_genes=45),
             'var', 'highly_variable'),
        ]
        for func, options, axis, key in cases:
            with self.subTest(operation=func.__name__):
                a = fixture(large=True)
                before = copy.deepcopy(a)
                result = func(a, **options)
                self.assertIsNot(result, a)
                unchanged(self, a, before)
                self.assertNotIn(key, getattr(a, axis))
                self.assertIn(key, getattr(result, axis))
                inplace = copy.deepcopy(a)
                self.assertIs(func(inplace, inplace=True, **options), inplace)
                if axis == 'layers':
                    matrix_equal(self, result.layers[key], inplace.layers[key])
                else:
                    pd.testing.assert_series_equal(getattr(result, axis)[key],
                                                   getattr(inplace, axis)[key])
                result.obs.iloc[0]['nested']['v'].append('result')
                result.var.iloc[0]['nested']['v'].append('result')
                result.raw.var.iloc[0]['nested']['v'].append('result')
                result.uns['other']['nested'].append('result')
                unchanged(self, a, before)

    def test_normalize_native_dense_sparse(self):
        for dense in [False, True]:
            a = fixture(dense)
            before = copy.deepcopy(a)
            native = ad.AnnData(sparse.csr_matrix(a.X, dtype=float))
            self.sc.pp.normalize_total(native, target_sum=1234.)
            self.sc.pp.log1p(native)
            result = normalize_log1p(a, source='layer:counts', target_sum=1234.)
            self.assertIsNot(result, a)
            self.assertIsInstance(result.layers['lognorm'], sparse.csr_matrix)
            np.testing.assert_allclose(result.layers['lognorm'].toarray(), native.X.toarray())
            unchanged(self, a, before)
            self.assertNotIn('lognorm', a.layers)
            self.assertIn('lognorm', result.layers)
            self.assertNotIn('log1p', result.uns)
            self.assertEqual(result.uns['sctidy']['pseudobulk'], before.uns['sctidy']['pseudobulk'])

    def test_normalize_zero_libraries(self):
        a = fixture(dense=True)
        a.layers['counts'][0] = 0
        with self.assertWarnsRegex(UserWarning, 'zero-library'):
            self.normalize_log1p_inplace(a, source='layer:counts')
        self.assertEqual(a.layers['lognorm'][0].nnz, 0)
        self.assertEqual(a.uns['sctidy']['scanpy_workflow']['normalize_log1p']['zero_library_cells'], 1)
        self.assertEqual(a.n_obs, 9)

    def test_normalize_noncanonical_source_unchanged(self):
        a = fixture()
        # Explicit noncanonical duplicate CSR entries, including zero.
        m = sparse.csr_matrix((np.array([3, 2, 0] * a.n_obs),
                               np.array([1, 1, 0] * a.n_obs),
                               np.arange(0, 3 * (a.n_obs + 1), 3)), shape=a.shape)
        a.layers['counts'] = m
        before = m.copy()
        self.normalize_log1p_inplace(a, source='layer:counts')
        matrix_equal(self, m, before)
        matrix_equal(self, a.layers['counts'], before)

    def test_normalize_protect_counts_and_existing_target(self):
        self.rejected(fixture(), normalize_log1p, source='X', set_x=True, overwrite=True)
        self.rejected(fixture(), normalize_log1p, source='layer:counts', layer='counts', overwrite=True)
        a = fixture()
        self.normalize_log1p_inplace(a, source='X')
        self.rejected(a, normalize_log1p, source='X')
        self.normalize_log1p_inplace(a, source='X', overwrite=True)

    def test_normalize_set_x_exact(self):
        a = fixture()
        before = copy.deepcopy(a)
        with self.assertWarnsRegex(UserWarning, 'not recomputed'):
            self.normalize_log1p_inplace(a, source='layer:counts', set_x=True)
        matrix_equal(self, a.X, a.layers['lognorm'])
        self.assertIsNot(a.X, a.layers['lognorm'])
        self.assertEqual(a.uns['log1p'], {'base': None})
        self.assertEqual(a.uns['other'], before.uns['other'])
        matrix_equal(self, a.layers['counts'], before.layers['counts'])
        matrix_equal(self, a.raw.X, before.raw.X)
        np.testing.assert_array_equal(a.obsm['rep'], before.obsm['rep'])
        matrix_equal(self, a.obsp['graph'], before.obsp['graph'])

    def test_normalize_registers_log1p_normalized_source(self):
        for flavor in ('scanpy', 'seurat'):
            a = fixture()
            before = copy.deepcopy(a.uns['sctidy'])
            out = normalize_log1p(a, source='layer:counts', route=flavor)
            entry = out.uns['sctidy']['sources']['layer:lognorm']
            self.assertEqual(entry['kind'], 'log1p_normalized')
            self.assertEqual((entry['source'], entry['route'], entry['key']), ('layer:counts', flavor, 'lognorm'))
            self.assertNotIn('X', out.uns['sctidy']['sources'])
            self.assertEqual(out.uns['sctidy']['pseudobulk'], {'keep': [1]})
            self.assertEqual(a.uns['sctidy'], before)    # copy mode leaves the input registry alone
        a = fixture()
        with self.assertWarnsRegex(UserWarning, 'not recomputed'):
            self.normalize_log1p_inplace(a, source='layer:counts', layer='ln', set_x=True)
        sources = a.uns['sctidy']['sources']
        self.assertEqual((sources['X']['kind'], sources['layer:ln']['kind']), ('log1p_normalized',) * 2)

    def test_raw_same_axis_normalize_hvg(self):
        a = fixture(large=True)
        self.normalize_log1p_inplace(a, source='raw')
        self.hvg_inplace(a, source='raw')
        self.assertIn('highly_variable', a.var)

    def test_raw_reordered_and_extra_refused(self):
        for axis in ['reverse', 'extra']:
            a = fixture(large=True)
            raw = a[:, ::-1].copy() if axis == 'reverse' else ad.AnnData(
                sparse.csr_matrix(np.ones((a.n_obs, a.n_vars + 1))),
                obs=pd.DataFrame(index=a.obs_names),
                var=pd.DataFrame(index=[f'z{i}' for i in range(a.n_vars + 1)]))
            a.raw = raw
            self.rejected(a, normalize_log1p, source='raw')
            self.rejected(a, select_highly_variable, source='raw', route='seurat', n_top_genes=20)

    def test_normalize_parameters(self):
        for name, values in [('target_sum', [True, 0, -1, np.inf, np.nan, '100']),
                             ('layer', [None, '', '  ', 12]), ('set_x', [1, None])]:
            for value in values:
                self.rejected(fixture(), normalize_log1p, source='X', **{name: value})

    def test_hvg_native_both_flavors_and_batches(self):
        for flavor in ['scanpy', 'seurat']:
            for batch_key in [None, 'batch']:
                with self.subTest(flavor=flavor, batch_column=batch_key):
                    a = fixture(large=True)
                    if flavor == 'scanpy':
                        self.normalize_log1p_inplace(a, source='layer:counts')
                    source = 'layer:lognorm' if flavor == 'scanpy' else 'layer:counts'
                    before = copy.deepcopy(a)
                    temp = ad.AnnData(a.layers[source[6:]].copy(),
                                      obs=pd.DataFrame(index=a.obs_names), var=pd.DataFrame(index=a.var_names))
                    if batch_key:
                        temp.obs['batch'] = a.obs['batch'].cat.remove_unused_categories()
                    self.sc.pp.highly_variable_genes(temp, flavor={'scanpy': 'seurat', 'seurat': 'seurat_v3'}[flavor], n_top_genes=45,
                                                     batch_key=batch_key, span=.3, n_bins=20)
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter('always')
                        # batch_combine='scanpy' is Scanpy's native batch rule compared here.
                        result = self.hvg_inplace(a, source=source, route=flavor, batch_column=batch_key,
                                                  batch_combine='scanpy')
                    self.assertFalse(any('Existing downstream' in str(item.message) for item in caught))
                    self.assertIs(result, a)
                    assert_frame_equal(a.var[list(temp.var)], temp.var)
                    assert_frame_equal(a.obs, before.obs)
                    matrix_equal(self, a.X, before.X)
                    for key in a.layers:
                        matrix_equal(self, a.layers[key], before.layers[key])
                    matrix_equal(self, a.raw.X, before.raw.X)
                    self.assertEqual(a.uns['hvg']['source'], source)
                    self.assertEqual(a.shape, before.shape)

    def test_hvg_flavor_switch_cleanup(self):
        a = fixture(large=True)
        self.hvg_inplace(a, batch_column='batch')
        self.normalize_log1p_inplace(a, source='layer:counts')
        self.rejected(a, select_highly_variable, source='layer:lognorm', route='scanpy', n_top_genes=45)
        self.hvg_inplace(a, source='layer:lognorm', route='scanpy', overwrite=True)
        for stale in ['variances', 'variances_norm', 'highly_variable_rank', 'highly_variable_nbatches']:
            self.assertNotIn(stale, a.var)
        self.hvg_inplace(a, overwrite=True)
        self.assertNotIn('dispersions', a.var)
        self.assertNotIn('dispersions_norm', a.var)
        self.assertIn('nested', a.var)
        self.assertIn('mito_declared', a.var)

    def test_hvg_old_family_conflict_even_if_not_current_output(self):
        for name in HVG_COLUMNS:
            a = fixture(large=True)
            a.var[name] = 1
            self.rejected(a, select_highly_variable, source='X', route='seurat', n_top_genes=45)
        a = fixture(large=True)
        a.uns['hvg'] = {'flavor': 'old'}
        self.rejected(a, select_highly_variable, source='X', route='seurat', n_top_genes=45)

    def test_hvg_parameters(self):
        defaults = dict(source='X', route='scanpy', n_top_genes=5)
        for name, values in [('route', ['cell_ranger', 1]),
                             ('n_top_genes', [True, 0, 14, 1.5]),
                             ('n_bins', [True, 1, 2.5]), ('span', [True, 0, 1.1, np.nan, np.inf])]:
            for value in values:
                options = {**defaults, name: value}
                self.rejected(fixture(), select_highly_variable, **options)

    def test_hvg_exclude_genes_masks_before_selection(self):
        cases = [('scanpy', None, 'scanpy'), ('scanpy', 'batch', 'scanpy'), ('seurat', None, 'scanpy'),
                 ('seurat', 'batch', 'scanpy'), ('seurat', 'batch', 'seurat')]
        for flavor, batch_key, combine in cases:
            with self.subTest(flavor=flavor, batch_column=batch_key, batch_combine=combine):
                a = fixture(large=True)
                if flavor == 'scanpy':
                    self.normalize_log1p_inplace(a, source='layer:counts')
                source = 'layer:lognorm' if flavor == 'scanpy' else 'layer:counts'
                options = dict(source=source, route=flavor, n_top_genes=45, batch_column=batch_key,
                               batch_combine=combine)
                unmasked = select_highly_variable(a, **options)
                excluded = list(unmasked.var_names[unmasked.var['highly_variable']][:3])
                keep = ~a.var_names.isin(excluded)
                # oracle: the same call on a matrix without the masked genes
                expected = select_highly_variable(a[:, keep].copy(), **options)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always')
                    result = select_highly_variable(a, exclude_genes=excluded + ['absentY'], **options)
                self.assertTrue(any('1 gene(s) absent' in str(w.message) for w in caught))
                self.assertNotIn('highly_variable', a.var)  # default copy
                columns = list(expected.var.columns.intersection(sorted(HVG_COLUMNS)))
                assert_frame_equal(result.var.loc[a.var_names[keep], columns], expected.var[columns])
                self.assertEqual(int(result.var['highly_variable'].sum()),
                                 int(expected.var['highly_variable'].sum()))  # refilled
                masked = result.var.loc[excluded]
                self.assertFalse(masked['highly_variable'].any())
                for name in set(columns) & {'means', 'variances', 'variances_norm', 'dispersions',
                                            'dispersions_norm', 'highly_variable_rank'}:
                    self.assertTrue(masked[name].isna().all(), name)
                if 'highly_variable_nbatches' in columns:
                    self.assertTrue((masked['highly_variable_nbatches'] == 0).all())
                    self.assertEqual(result.var['highly_variable_nbatches'].dtype,
                                     expected.var['highly_variable_nbatches'].dtype)
                self.assertEqual(result.uns['hvg']['exclude_genes'], excluded + ['absentY'])
                self.assertEqual(result.uns['hvg']['excluded_genes'], excluded)
        # a single string is one gene; no exclusion records nothing
        one = select_highly_variable(fixture(large=True), source='layer:counts', route='seurat',
                                     n_top_genes=45, exclude_genes=excluded[0])
        self.assertFalse(one.var.loc[excluded[0], 'highly_variable'])
        self.assertNotIn('exclude_genes', self.hvg_inplace(fixture(large=True)).uns['hvg'])

    def test_hvg_exclude_genes_rejects_bad(self):
        for value in [1, [''], ['ok', None], [' '], b'x', {'a': 1}]:
            self.rejected(fixture(large=True), select_highly_variable, source='layer:counts',
                          route='seurat', n_top_genes=45, exclude_genes=value)
        a = fixture(large=True)
        self.rejected(a, select_highly_variable, source='layer:counts', route='seurat',
                      n_top_genes=a.n_vars - 1, exclude_genes=list(a.var_names[:2]))

    def test_hvg_batches_reject_bad(self):
        for values in [[1] * 9, ['a'] * 8 + [None], ['a'] * 8 + [' ']]:
            a = fixture()
            a.obs['bad'] = values
            self.rejected(a, select_highly_variable, source='X', route='scanpy', n_top_genes=5, batch_column='bad',
                          batch_combine='scanpy')
        for key in ['missing', '', 1]:
            self.rejected(fixture(), select_highly_variable, source='X', route='scanpy', n_top_genes=5, batch_column=key,
                          batch_combine='scanpy')

    def test_seurat_integer_values_are_not_guessed_counts(self):
        a = fixture(large=True)
        # Integer-valued log1p can be a valid semantic declaration. Spy that real
        # Scanpy is invoked; do not reject solely on integrality.
        a.layers['declared'] = sparse.csr_matrix(np.floor(np.log1p(a.X.toarray())))
        with patch.object(self.sc.pp, 'highly_variable_genes', wraps=self.sc.pp.highly_variable_genes) as call:
            self.hvg_inplace(a, source='layer:declared', route='scanpy')
        self.assertEqual(call.call_count, 1)

    def test_seurat_noncanonical_validate_logical_values(self):
        a = fixture(large=True)
        self.normalize_log1p_inplace(a, source='layer:counts')
        m = a.layers['lognorm'].tocoo()
        # Doubled fragments include negative storage, but logical values valid.
        # COO -> CSR would canonicalize; build CSR with duplicates by row.
        rows = np.repeat(np.arange(a.n_obs), np.diff(a.layers['lognorm'].indptr) * 2)
        order = np.argsort(np.tile(m.row, 2), kind='stable')
        vals = np.concatenate([m.data * 2, -m.data])[order]
        cols = np.tile(m.col, 2)[order]
        a.layers['dup'] = sparse.csr_matrix((vals, cols, np.r_[0, np.cumsum(np.bincount(rows, minlength=a.n_obs))]), shape=a.shape)
        before = a.layers['dup'].copy()
        self.hvg_inplace(a, source='layer:dup', route='scanpy')
        matrix_equal(self, a.layers['dup'], before)

    def test_count_validation_all_operations(self):
        for value in [-1., np.nan, np.inf, .5, float(2**63)]:
            for function, options in [(normalize_log1p, {}),
                                      (select_highly_variable, dict(route='seurat', n_top_genes=5))]:
                a = fixture(dense=True)
                a.layers['bad'] = a.X.astype(float)
                a.layers['bad'][0, 0] = value
                self.rejected(a, function, source='layer:bad', **options)

    def test_conservative_overflow_bound(self):
        for function, options in [(normalize_log1p, {}),
                                  (select_highly_variable, dict(route='seurat', n_top_genes=5))]:
            a = fixture(dense=True)
            a.layers['counts'][:] = 0
            a.layers['counts'][0, :2] = 2**62
            self.rejected(a, function, source='layer:counts', **options)

    def test_log_input_validation(self):
        for dtype, value in [(float, -1), (float, np.nan), (float, np.inf), (complex, 1j), (bool, True)]:
            a = fixture(dense=True)
            a.layers['bad'] = a.X.astype(dtype)
            a.layers['bad'][0, 0] = value
            self.rejected(a, select_highly_variable, source='layer:bad', route='scanpy', n_top_genes=5)

    def test_bad_sources_all_operations(self):
        for source in ['counts', 'layer:missing', None, 'rawmissing']:
            for function, options in [(normalize_log1p, {}),
                                      (select_highly_variable, dict(route='scanpy', n_top_genes=5))]:
                self.rejected(fixture(), function, source=source, **options)
        a = fixture()
        a.raw = None
        self.rejected(a, normalize_log1p, source='raw')

    def test_ids_columns_strict_all_operations(self):
        for axis in ['obs', 'var']:
            for function, options in [(normalize_log1p, {}),
                                      (select_highly_variable, dict(route='scanpy', n_top_genes=5))]:
                a = fixture()
                getattr(a, axis).index = ['dup'] * len(getattr(a, axis))
                self.rejected(a, function, source='X', **options)
        a = fixture()
        a.var.columns = ['dup'] * len(a.var.columns)
        self.rejected(a, normalize_log1p, source='X')

    def test_view_and_copy_nested_isolation(self):
        for function, options in [(normalize_log1p, {}),
                                  (select_highly_variable, dict(route='seurat', n_top_genes=45))]:
            a = fixture(large=True)
            a.obsm['frame'] = pd.DataFrame({'nested': [{'v': [1]} for _ in range(a.n_obs)]}, index=a.obs_names)
            view = a[:120, :300]
            before = copy.deepcopy(a)
            with self.assertRaisesRegex(ValueError, 'view'):
                function(view, source='layer:counts', inplace=True, **options)
            unchanged(self, a, before)
            result = function(view, source='layer:counts', **options)
            self.assertFalse(result.is_view)
            for frame, original in [(result.obs, a.obs), (result.var, a.var),
                                    (result.raw.var, a.raw.var), (result.obsm['frame'], a.obsm['frame'])]:
                frame.iloc[0]['nested']['v'].append('new')
                self.assertNotIn('new', original.iloc[0]['nested']['v'])
            result.uns['other']['nested'].append(5)
            self.assertEqual(a.uns['other']['nested'], [1])
            result.uns['sctidy']['pseudobulk']['keep'].append(5)
            self.assertEqual(a.uns['sctidy']['pseudobulk']['keep'], [1])
            self.assertNotIn('scanpy_workflow', a.uns['sctidy'])

    def test_copy_nonview_isolation(self):
        a = fixture()
        before = copy.deepcopy(a)
        result = normalize_log1p(a, source='X', inplace=False)
        unchanged(self, a, before)
        # Matrices are shared read-only (slot-level sharing): writing through the result raises.
        with self.assertRaisesRegex(ValueError, 'read-only'):
            result.layers['counts'].data[:] = 0
        matrix_equal(self, a.layers['counts'], before.layers['counts'])
        result.obs.iloc[0]['nested']['v'].append('x')
        self.assertEqual(a.obs.iloc[0]['nested']['v'], [0])

    def test_backed_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            a = ad.AnnData(sparse.csr_matrix(np.ones((3, 4))))
            path = Path(d) / 'backed.h5ad'
            a.write_h5ad(path)
            backed = ad.read_h5ad(path, backed='r')
            try:
                for function, options in [(normalize_log1p, {}),
                                          (select_highly_variable, dict(route='scanpy', n_top_genes=2))]:
                    with self.assertRaisesRegex(ValueError, 'backed'):
                        function(backed, source='X', inplace=False, **options)
            finally:
                backed.file.close()

    def test_bad_audit_namespaces_preserved(self):
        for bad in ['root', 'workflow', 'operation']:
            for function, options in [(normalize_log1p, {}),
                                      (select_highly_variable, dict(route='seurat', n_top_genes=45))]:
                a = fixture(large=True)
                if bad == 'root':
                    a.uns['sctidy'] = 'unknown'
                elif bad == 'workflow':
                    a.uns['sctidy']['scanpy_workflow'] = 'unknown'
                else:
                    a.uns['sctidy']['scanpy_workflow'] = {function.__name__: 'unknown'}
                self.rejected(a, function, source='X', **options)

    def test_audit_unknown_keys_preserved_latest_only(self):
        a = fixture()
        a.uns['sctidy']['scanpy_workflow'] = {'future_operation': {'hello': [1]},
                                            'normalize_log1p': {'future_key': 'keep'}}
        self.normalize_log1p_inplace(a, source='X')
        self.normalize_log1p_inplace(a, source='raw', overwrite=True)
        workflow = a.uns['sctidy']['scanpy_workflow']
        self.assertEqual(workflow['normalize_log1p']['source'], 'raw')
        self.assertEqual(workflow['normalize_log1p']['future_key'], 'keep')
        self.assertEqual(workflow['future_operation'], {'hello': [1]})

    def test_injected_scanpy_late_failure_atomic_all(self):
        for function, name, options in [
            (normalize_log1p, 'log1p', {'route': 'scanpy'}),  # the Seurat port has no sc.pp call
            (select_highly_variable, 'highly_variable_genes', dict(route='seurat', n_top_genes=45)),
        ]:
            a = fixture(large=True)
            before = copy.deepcopy(a)
            native = getattr(self.sc.pp, name)
            def late(temp, *args, **kwargs):
                native(temp, *args, **kwargs)
                raise RuntimeError('injected after native calculation')
            with patch.object(self.sc.pp, name, side_effect=late):
                with self.assertRaisesRegex(RuntimeError, 'injected'):
                    function(a, source='layer:counts', **options)
            unchanged(self, a, before)

    def test_injected_candidate_failure_atomic_all(self):
        from sctidy.pp import scanpy_workflow as workflow
        for function, options in [(normalize_log1p, {}),
                                  (select_highly_variable, dict(route='seurat', n_top_genes=45))]:
            a = fixture(large=True)
            before = copy.deepcopy(a)
            # Failure after all Scanpy math and candidate columns, before commit.
            with patch.object(workflow, '_audit', side_effect=RuntimeError('candidate failed')):
                with self.assertRaisesRegex(RuntimeError, 'candidate failed'):
                    function(a, source='layer:counts', **options)
            unchanged(self, a, before)

    def test_metadata_deepcopy_failure_atomic(self):
        class Broken:
            def __deepcopy__(self, memo):
                raise RuntimeError('no copy')
        a = fixture()
        a.obs['bad'] = [Broken()] * a.n_obs
        obs_columns = list(a.obs)
        with self.assertRaisesRegex(TypeError, 'deepcopy'):
            normalize_log1p(a, source='X')
        self.assertEqual(list(a.obs), obs_columns)
        self.assertNotIn('scanpy_workflow', a.uns['sctidy'])

    def test_missing_skmisc_explicit_error(self):
        import builtins
        original = builtins.__import__
        def missing(name, *args, **kwargs):
            if name.startswith('skmisc'):
                raise ImportError('injected missing skmisc')
            return original(name, *args, **kwargs)
        a = fixture(large=True)
        before = copy.deepcopy(a)
        with patch('builtins.__import__', side_effect=missing):
            with self.assertRaisesRegex(ImportError, 'requires skmisc'):
                self.hvg_inplace(a)
        unchanged(self, a, before)

    def test_no_whole_matrix_toarray(self):
        a = fixture(large=True)
        with patch.object(sparse.csr_matrix, 'toarray', side_effect=AssertionError('CSR densify')),	\
             patch.object(sparse.csc_matrix, 'toarray', side_effect=AssertionError('CSC densify')):
            self.normalize_log1p_inplace(a, source='layer:counts')
            self.hvg_inplace(a, batch_column='batch')
            self.hvg_inplace(a, source='layer:lognorm', route='scanpy', batch_column='batch',
                             batch_combine='scanpy', overwrite=True)

    def test_flags_strict(self):
        for function, options in [(normalize_log1p, {}),
                                  (select_highly_variable, dict(route='scanpy', n_top_genes=5))]:
            for name in ['inplace', 'overwrite']:
                self.rejected(fixture(), function, source='X', **options, **{name: 1})

    def test_counts_bool_complex_refused(self):
        for dtype in [bool, complex]:
            for function, options in [(normalize_log1p, {}),
                                      (select_highly_variable, dict(route='seurat', n_top_genes=5))]:
                a = fixture(dense=True)
                a.layers['bad'] = a.X.astype(dtype)
                self.rejected(a, function, source='layer:bad', **options)

    def test_no_full_anndata_copy_for_analysis(self):
        a = fixture(large=True)
        with patch.object(ad.AnnData, 'copy', side_effect=AssertionError('full copy')):
            self.normalize_log1p_inplace(a, source='layer:counts')
            self.hvg_inplace(a)

    def test_copy_uns_preparation_failure_atomic(self):
        from sctidy.pp import scanpy_workflow as workflow
        for function, options in [(normalize_log1p, {}),
                                  (select_highly_variable, dict(route='seurat', n_top_genes=45))]:
            a = fixture(large=True)
            before = copy.deepcopy(a)
            with patch.object(workflow, '_copy_uns_for_target', side_effect=RuntimeError('copy candidate failed')):
                with self.assertRaisesRegex(RuntimeError, 'copy candidate failed'):
                    function(a, source='layer:counts', inplace=False, **options)
            unchanged(self, a, before)

    def test_raw_ids_and_columns_strict(self):
        a = fixture()
        a.raw.var.index = ['dup'] * a.raw.n_vars
        self.rejected(a, normalize_log1p, source='raw')
        a = fixture()
        a.raw.var.columns = ['dup'] * len(a.raw.var.columns)
        self.rejected(a, normalize_log1p, source='raw')

    def test_seurat_duplicate_logical_negative_rejected(self):
        a = fixture()
        a.layers['bad'] = sparse.csr_matrix((np.array([1., -2.]),
                                            np.array([0, 0]),
                                            np.r_[0, np.repeat(2, a.n_obs)]), shape=a.shape)
        self.rejected(a, select_highly_variable, source='layer:bad', route='scanpy', n_top_genes=5)

    def test_h5ad_actual_writer_none_audit(self):
        a = ad.AnnData(sparse.csr_matrix(np.random.default_rng(32).poisson(3, (100, 240)) +
                                       np.arange(240)[None, :] % 13))
        # Avoid unrelated arbitrary nested object cells, not settings changes.
        a.layers['counts'] = a.X.copy()
        self.normalize_log1p_inplace(a, source='layer:counts', set_x=True)
        self.hvg_inplace(a, source='X', route='scanpy', n_top_genes=30)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'workflow.h5ad'
            a.write_h5ad(p)
            b = ad.read_h5ad(p)
        self.assertIsNone(b.uns['log1p']['base'])
        self.assertIsNone(b.uns['hvg']['batch_key'])
        self.assertEqual(b.uns['hvg']['source'], 'X')
        matrix_equal(self, a.layers['counts'], b.layers['counts'])


if __name__ == '__main__':
    unittest.main()
