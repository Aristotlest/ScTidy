"""Synthetic native backends and failure-atomicity contracts; no real data."""
import copy
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import warnings
from unittest.mock import patch

import anndata as ad
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
from scipy import sparse

from sctidy.clustering import graph_clusters as gc
from sctidy.pp import dimensionality as d

HAS_SCANPY = importlib.util.find_spec('scanpy') is not None


def fixture(n=24, p=14, dense=False):
    rng = np.random.default_rng(918)
    x = rng.normal(size=(n, p))
    a = ad.AnnData(x if dense else sparse.csr_matrix(x),
                   obs=pd.DataFrame(index=[f'c{i}' for i in range(n)]),
                   var=pd.DataFrame(index=[f'g{i}' for i in range(p)]))
    a.layers['saved'] = a.X.copy()
    a.obs['nested'] = [{'v': [i]} for i in range(n)]
    a.var['nested'] = [{'v': [i]} for i in range(p)]
    a.obs['class'] = pd.Categorical(['b', 'a'] * (n // 2), categories=['unused', 'a', 'b'], ordered=True)
    a.obs['nullable'] = pd.array([None] + list(range(n-1)), dtype='Int64')
    a.var['highly_variable'] = np.arange(p) % 2 == 0
    a.obsm['rep'] = rng.normal(size=(n, 5))
    a.obsm['frame'] = pd.DataFrame({'v': [{'x': [i]} for i in range(n)]}, index=a.obs_names)
    a.uns['sctidy'] = {'pseudobulk': {'keep': [1]}, 'scanpy_workflow': {'keep': [2]}}
    a.uns['user'] = {'keep': [3]}
    a.raw = a.copy()
    return a


def matrix_equal(x, y):
    if sparse.issparse(x):
        assert type(x) == type(y)
        for attr in ('data', 'indices', 'indptr'):
            np.testing.assert_array_equal(getattr(x, attr), getattr(y, attr))
    else:
        np.testing.assert_array_equal(x, y)


def snapshot(a):
    # Pickle bytes are not a canonical equivalence for AnnData. Preserve native
    # buffers, tables and serialized ordinary uns independently for failure tests.
    return a.copy()


def unchanged(t, a, b):
    assert_frame_equal(a.obs, b.obs)
    assert_frame_equal(a.var, b.var)
    matrix_equal(a.X, b.X)
    for name in ('layers', 'obsm', 'varm', 'obsp'):
        t.assertEqual(set(getattr(a, name)), set(getattr(b, name)))
        for key in getattr(a, name):
            x, y = getattr(a, name)[key], getattr(b, name)[key]
            if isinstance(x, pd.DataFrame):
                assert_frame_equal(x, y)
            else:
                matrix_equal(x, y)
    from anndata.tests.helpers import assert_equal
    assert_equal(a.uns, b.uns)
    if a.raw is not None:
        matrix_equal(a.raw.X, b.raw.X)
        assert_frame_equal(a.raw.var, b.raw.var)


class ImportContract(unittest.TestCase):
    def test_scanpy_is_lazy_and_missing_call_is_explicit(self):
        code = """
import sys
sys.modules['scanpy'] = None
from sctidy.pp import dimensionality as d
import anndata as ad
import numpy as np
assert 'scanpy' in sys.modules and sys.modules['scanpy'] is None
try:
 d.run_pca(ad.AnnData(np.eye(5)), source='X', n_comps=2)
except ImportError:
 pass
else:
 raise AssertionError('missing dependency was not reported')
"""
        result = subprocess.run([sys.executable, '-c', code], cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


@unittest.skipUnless(HAS_SCANPY, 'Scanpy unavailable; native dimensionality tests require Scanpy')
class DimensionalityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import scanpy as sc
        cls.sc = sc
        cls.graph = fixture()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            d.build_neighbors(cls.graph, route='scanpy', reduction='rep', n_neighbors=5, inplace=True)

    def setUp(self):
        self.warnings = warnings.catch_warnings()
        self.warnings.__enter__()
        warnings.simplefilter('ignore', UserWarning)

    def tearDown(self):
        self.warnings.__exit__(None, None, None)

    def neighbors_inplace(self, a, **kw):
        kw.setdefault('inplace', True)
        return d._build_scanpy_neighbors(a, **kw)

    def umap_inplace(self, a, **kw):
        kw.setdefault('inplace', True)
        return d.run_scanpy_umap(a, **kw)

    def leiden_inplace(self, a, **kw):
        kw.setdefault('inplace', True)
        return gc._cluster_leiden(a, **kw)

    def pca_inplace(self, a, **kw):
        kw.setdefault('inplace', True)
        return d.run_pca(a, source='X', n_comps=3, **kw)

    def graphcopy(self):
        return self.graph.copy()

    def test_native_pca_all_features_ignores_hvg(self):
        a = fixture()
        ref = ad.AnnData(a.X.astype(np.float64))
        self.sc.pp.pca(ref, n_comps=3, mask_var=None, zero_center=True, svd_solver='arpack', random_state=0)
        self.pca_inplace(a)
        np.testing.assert_allclose(a.obsm['X_pca'], ref.obsm['X_pca'])
        np.testing.assert_allclose(a.varm['PCs'], ref.varm['PCs'])
        np.testing.assert_allclose(a.uns['pca']['variance_ratio'], ref.uns['pca']['variance_ratio'])
        self.assertIsNone(a.uns['pca']['params']['mask_var'])

    def test_native_pca_mask_full_feature_loadings(self):
        a = fixture()
        ref = ad.AnnData(a.X.copy(), var=a.var[['highly_variable']].copy())
        self.sc.pp.pca(ref, n_comps=3, mask_var='highly_variable', random_state=0, svd_solver='arpack')
        self.pca_inplace(a, mask_var='highly_variable')
        np.testing.assert_allclose(a.obsm['X_pca'], ref.obsm['X_pca'])
        np.testing.assert_allclose(a.varm['PCs'], ref.varm['PCs'])
        self.assertTrue((a.varm['PCs'][~a.var.highly_variable] == 0).all())

    def test_dense_negative_scaled_input(self):
        a = fixture(dense=True)
        before = a.X.copy()
        self.pca_inplace(a)
        np.testing.assert_array_equal(a.X, before)
        self.assertTrue(np.isfinite(a.obsm['X_pca']).all())

    def test_layer_not_source_x(self):
        a, b = fixture(), fixture()
        b.X = sparse.csr_matrix(np.full(b.shape, np.nan))
        for x in (a, b):
            d.run_pca(x, source='layer:saved', n_comps=3, inplace=True)
        np.testing.assert_array_equal(a.obsm['X_pca'], b.obsm['X_pca'])

    def test_raw_axis_exact(self):
        a = fixture()
        d.run_pca(a, source='raw', n_comps=3)
        b = fixture()
        b.raw = b[:, ::-1].copy()
        old = snapshot(b)
        with self.assertRaisesRegex(ValueError, 'exactly match'):
            d.run_pca(b, source='raw', n_comps=3)
        unchanged(self, b, old)
        b = fixture()[:, :-1].copy()
        with self.assertRaises(ValueError):
            d.run_pca(b, source='raw', n_comps=3)

    def test_pca_sparse_no_densify_or_whole_copy(self):
        a = fixture()
        with patch.object(sparse.csr_matrix, 'toarray', side_effect=AssertionError('densify')), patch.object(sparse.csc_matrix, 'toarray', side_effect=AssertionError('densify')), patch.object(ad.AnnData, 'copy', side_effect=AssertionError('whole copy')):
            self.pca_inplace(a)

    def test_pca_custom_native_mapping_and_defaults_preserved(self):
        a = fixture()
        self.pca_inplace(a)
        before = a.obsm['X_pca'].copy()
        old_loadings = a.varm['PCs'].copy()
        self.pca_inplace(a, key_added='alt')
        self.assertIn('X_alt', a.obsm)
        self.assertNotIn('alt', a.obsm)
        self.assertIn('alt', a.varm)
        np.testing.assert_array_equal(before, a.obsm['X_pca'])
        np.testing.assert_array_equal(old_loadings, a.varm['PCs'])

    def test_pca_ncomps_mask_contract(self):
        for kw in [dict(n_comps=True), dict(n_comps=0), dict(n_comps=14), dict(n_comps=3.0), dict(mask_var=[True]*14), dict(mask_var='absent')]:
            with self.subTest(kw=kw), self.assertRaises((ValueError, TypeError)):
                params = dict(source='X', n_comps=3); params.update(kw)
                d.run_pca(fixture(), **params)
        for col in [[True]*13+[None], [0, 1]*7, [False]*14, [True]+[False]*13]:
            a = fixture(); a.var['mask'] = col
            with self.assertRaises(ValueError):
                d.run_pca(a, source='X', n_comps=1, mask_var='mask')

    def test_pca_degenerate_no_partial_result(self):
        for value in [0., 1.]:
            a = fixture(dense=True); a.X[:] = value
            old = snapshot(a)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                with self.assertRaises(ValueError):
                    self.pca_inplace(a)
            unchanged(self, a, old)

    def test_source_bad_numeric_types(self):
        for dtype in [bool, complex, object]:
            a = fixture(dense=True); a.X = np.ones(a.shape, dtype=dtype)
            with self.assertRaises((ValueError, TypeError)):
                self.pca_inplace(a)
        for value in [np.nan, np.inf]:
            a = fixture(dense=True); a.X[0, 0] = value
            with self.assertRaises(ValueError): self.pca_inplace(a)

    def test_noncanonical_sparse_logical_values_and_storage(self):
        a = fixture()
        x = sparse.csr_matrix((np.array([2., -2., 3., 1.]), np.array([1, 1, 0, 2]), np.array([0,4]+[4]*(a.n_obs-1))), shape=a.shape)
        a.X = x
        old = snapshot(a)
        # Logical finite values; negatives in expression are allowed.
        self.pca_inplace(a)
        matrix_equal(a.X, old.X)
        self.assertFalse(a.X.has_canonical_format)

    def test_native_neighbors_and_npcs_consumed(self):
        a = fixture()
        self.neighbors_inplace(a, reduction='rep', n_neighbors=5, n_pcs=2)
        ref = ad.AnnData(X=None, shape=a.shape)
        ref.obsm['rep'] = a.obsm['rep'][:, :2].copy()
        self.sc.pp.neighbors(ref, use_rep='rep', n_neighbors=5, method='umap', metric='euclidean', random_state=0)
        np.testing.assert_allclose(a.obsp['distances'].toarray(), ref.obsp['distances'].toarray())
        np.testing.assert_allclose(a.obsp['connectivities'].toarray(), ref.obsp['connectivities'].toarray())
        self.assertEqual(a.uns['neighbors']['params']['n_pcs'], 2)

    def test_neighbors_independent_of_x_and_no_copy(self):
        a, b = fixture(), fixture()
        b.X = sparse.csr_matrix(np.full(b.shape, np.nan))
        with patch.object(ad.AnnData, 'copy', side_effect=AssertionError('whole copy')):
            for x in (a, b): self.neighbors_inplace(x, reduction='rep', n_neighbors=5)
        matrix_equal(a.obsp['connectivities'], b.obsp['connectivities'])

    def test_neighbors_dataframe_and_sparse(self):
        for mode in ['frame', 'sparse']:
            a = fixture()
            a.obsm['r'] = (pd.DataFrame(a.obsm['rep'], index=a.obs_names) if mode == 'frame' else sparse.csr_matrix(a.obsm['rep']))
            if mode == 'frame': a.obsm['r'].columns = [f'd{i}' for i in range(5)]
            self.neighbors_inplace(a, reduction='r', n_neighbors=5)
            np.testing.assert_allclose(a.obsp['distances'].toarray(), self.graph.obsp['distances'].toarray(), atol=1e-14)

    def test_neighbors_sparse_noncanonical_input_unchanged(self):
        a = fixture(); x = sparse.csr_matrix(a.obsm['rep'])
        x = sparse.csr_matrix((np.repeat(x.data / 2, 2), np.repeat(x.indices, 2), x.indptr*2), shape=x.shape)
        a.obsm['r'] = x; old = x.copy()
        self.neighbors_inplace(a, reduction='r', n_neighbors=5)
        matrix_equal(x, old)
        self.assertFalse(x.has_canonical_format)

    def test_neighbors_custom_keys_preserve_default(self):
        a = self.graphcopy(); old = a.obsp['connectivities'].copy()
        self.neighbors_inplace(a, reduction='rep', n_neighbors=6, key_added='alt')
        self.assertEqual(a.uns['alt']['connectivities_key'], 'alt_connectivities')
        self.assertEqual(a.uns['alt']['distances_key'], 'alt_distances')
        matrix_equal(a.obsp['connectivities'], old)

    def test_neighbors_old_external_references_retained(self):
        a = self.graphcopy()
        a.obsp['user_d'] = a.obsp['distances'].copy(); a.obsp['user_c'] = a.obsp['connectivities'].copy()
        a.uns['neighbors']['distances_key'] = 'user_d'; a.uns['neighbors']['connectivities_key'] = 'user_c'
        old = a.obsp['user_c'].copy()
        before = snapshot(a)
        with self.assertRaises(ValueError):
            self.neighbors_inplace(a, reduction='rep', n_neighbors=6, overwrite=True)
        unchanged(self, a, before)
        del a.obsp['distances']; del a.obsp['connectivities']
        with self.assertWarnsRegex(UserWarning, 'preserved'):
            self.neighbors_inplace(a, reduction='rep', n_neighbors=6, overwrite=True)
        matrix_equal(a.obsp['user_c'], old)
        self.assertEqual(a.uns['neighbors']['connectivities_key'], 'connectivities')

    def test_neighbors_bad_contract(self):
        for kw in [dict(reduction='X'), dict(reduction='X_rep'), dict(n_neighbors=True), dict(n_neighbors=1), dict(n_neighbors=24), dict(n_pcs=0), dict(n_pcs=True), dict(n_pcs=6)]:
            params = dict(reduction='rep', n_neighbors=5); params.update(kw)
            with self.subTest(kw=kw), self.assertRaises(ValueError): self.neighbors_inplace(fixture(), **params)
        for rep in [np.zeros((24, 0)), np.ones((24, 2), bool), np.full((24,2), np.inf), np.ones((24, 2), complex)]:
            a = fixture(); a.obsm['bad'] = rep
            with self.assertRaises(ValueError): self.neighbors_inplace(a, reduction='bad', n_neighbors=5)
        a = fixture(n=2)
        with self.assertRaises(ValueError): self.neighbors_inplace(a, reduction='rep', n_neighbors=1)

    def test_dataframe_alignment_rejected(self):
        a = fixture()
        a.obsm['r'] = pd.DataFrame(a.obsm['rep'], index=a.obs_names, columns=list('abcde'))
        # Bypass AnnData setter to emulate external in-place frame-index changes.
        a.obsm['r'].index = a.obs_names[::-1]
        with self.assertRaises(ValueError): self.neighbors_inplace(a, reduction='r', n_neighbors=5)

    def test_native_umap_random_graph_only(self):
        a = self.graphcopy()
        ref = ad.AnnData(X=None, shape=a.shape)
        ref.obsp.update({k: v.copy() for k,v in a.obsp.items()})
        ref.uns['neighbors'] = copy.deepcopy(a.uns['neighbors'])
        ref.uns['neighbors']['params'].update(use_rep='X', n_pcs=None)
        self.sc.tl.umap(ref, neighbors_key='neighbors', random_state=7, init_pos='random', maxiter=200)
        self.umap_inplace(a, neighbors_key='neighbors', random_seed=7)
        np.testing.assert_array_equal(a.obsm['X_umap'], ref.obsm['X_umap'])
        self.assertEqual(a.uns['umap']['params']['neighbors_key'], 'neighbors')

    def test_umap_custom_mapping_and_default_preserved(self):
        a = self.graphcopy()
        self.umap_inplace(a, neighbors_key='neighbors')
        before = a.obsm['X_umap'].copy()
        self.umap_inplace(a, neighbors_key='neighbors', key_added='alt')
        self.assertIn('X_alt', a.obsm); self.assertNotIn('alt', a.obsm)
        np.testing.assert_array_equal(before, a.obsm['X_umap'])

    def test_umap_no_source_rep_or_whole_copy(self):
        a, b = self.graphcopy(), self.graphcopy()
        b.X = sparse.csr_matrix(np.full(b.shape, np.nan)); del b.obsm['rep']
        with patch.object(ad.AnnData, 'copy', side_effect=AssertionError('whole copy')):
            self.umap_inplace(a, neighbors_key='neighbors'); self.umap_inplace(b, neighbors_key='neighbors')
        np.testing.assert_array_equal(a.obsm['X_umap'], b.obsm['X_umap'])

    def test_umap_parameter_contract(self):
        for kw in [dict(min_dist=True), dict(min_dist=-1), dict(min_dist=np.nan), dict(min_dist=2, spread=1), dict(spread=0), dict(spread=np.inf), dict(n_components=23), dict(n_components=True), dict(n_components=0)]:
            with self.subTest(kw=kw), self.assertRaises(ValueError): self.umap_inplace(self.graphcopy(), neighbors_key='neighbors', **kw)
        a = self.graphcopy()
        self.umap_inplace(a, neighbors_key='neighbors', min_dist=0., n_components=1)
        self.assertEqual(a.obsm['X_umap'].shape, (24, 1))

    def test_native_leiden_actual_categorical(self):
        a = self.graphcopy(); ref = a.copy()
        self.sc.tl.leiden(ref, neighbors_key='neighbors', flavor='igraph', directed=False, use_weights=True, n_iterations=2, resolution=1.2, random_state=8)
        self.leiden_inplace(a, neighbors_key='neighbors', resolution=1.2, random_seed=8)
        pd.testing.assert_series_equal(a.obs.scanpy_leiden_res_1_2.rename('leiden'), ref.obs.leiden)
        self.assertTrue(all(isinstance(v, str) for v in a.obs.scanpy_leiden_res_1_2))
        self.assertGreater(a.obs.scanpy_leiden_res_1_2.nunique(), 1)
        self.assertEqual(a.uns['scanpy_leiden_res_1_2']['params']['flavor'], 'igraph')

    def test_leiden_custom_namespace(self):
        a = self.graphcopy()
        self.leiden_inplace(a, neighbors_key='neighbors')
        old = a.obs.scanpy_leiden_res_1_0.copy()
        self.leiden_inplace(a, neighbors_key='neighbors', key_added='groups')
        pd.testing.assert_series_equal(old, a.obs.scanpy_leiden_res_1_0)
        self.assertIn('groups', a.uns)

    def test_leiden_resolution_and_missing_igraph(self):
        for resolution in [0, -1, True, np.inf, np.nan, '1']:
            with self.assertRaises(ValueError): self.leiden_inplace(self.graphcopy(), neighbors_key='neighbors', resolution=resolution)
        a = self.graphcopy(); before = snapshot(a)
        with patch.dict(sys.modules, {'igraph': None}), self.assertRaisesRegex(ImportError, 'igraph'):
            self.leiden_inplace(a, neighbors_key='neighbors')
        unchanged(self, a, before)

    def test_same_seed_entire_chain_200_by_100(self):
        a, b = fixture(200,100), fixture(200,100)
        for x in (a,b):
            d.run_pca(x, source='layer:saved', n_comps=10, random_seed=19, inplace=True)
            self.neighbors_inplace(x, reduction='pca', n_neighbors=10, n_pcs=10, random_seed=19)
            self.umap_inplace(x, neighbors_key='neighbors', random_seed=19)
            self.leiden_inplace(x, neighbors_key='neighbors', random_seed=19)
        for key in ('X_pca','X_umap'): np.testing.assert_array_equal(a.obsm[key], b.obsm[key])
        for key in ('distances','connectivities'): matrix_equal(a.obsp[key], b.obsp[key])
        pd.testing.assert_series_equal(a.obs.scanpy_leiden_res_1_0, b.obs.scanpy_leiden_res_1_0)

    def test_all_output_families_conflict_even_single_residual(self):
        cases = [(self.pca_inplace, {}, [('obsm','X_pca'),('varm','PCs'),('uns','pca')]),
                 (self.neighbors_inplace, dict(reduction='rep',n_neighbors=5), [('obsp','distances'),('obsp','connectivities'),('uns','neighbors')]),
                 (self.umap_inplace, dict(neighbors_key='neighbors'), [('obsm','X_umap'),('uns','umap')]),
                 (self.leiden_inplace, dict(neighbors_key='neighbors'), [('obs','scanpy_leiden_res_1_0'),('uns','scanpy_leiden_res_1_0')])]
        for func, kw, families in cases:
            base = self.graphcopy() if func in (self.umap_inplace, self.leiden_inplace) else fixture()
            good = func(base.copy(), **kw)
            for axis,key in families:
                a = base.copy(); getattr(a,axis)[key] = copy.deepcopy(getattr(good,axis)[key])
                old = snapshot(a)
                with self.subTest(func=func,axis=axis), self.assertRaises(ValueError): func(a, **kw)
                unchanged(self,a,old)
                if func == self.neighbors_inplace and axis == 'obsp':
                    with self.assertRaises(ValueError): func(a, overwrite=True, **kw)
                    unchanged(self, a, old)
                else:
                    self.assertIs(func(a, overwrite=True, **kw), a)

    def test_cross_kind_conflicts_even_overwrite(self):
        funcs = [(self.pca_inplace,{}),(self.neighbors_inplace,dict(reduction='rep',n_neighbors=5)),(self.umap_inplace,dict(neighbors_key='neighbors')),(self.leiden_inplace,dict(neighbors_key='neighbors'))]
        for create, ckw in funcs:
            a = self.graphcopy(); create(a, key_added='alt', **ckw)
            for other, okw in funcs:
                if other == create: continue
                b = a.copy(); old = snapshot(b)
                with self.subTest(create=create,other=other), self.assertRaises(ValueError): other(b, key_added='alt', overwrite=True, **okw)
                unchanged(self,b,old)
        # Latest record still protects an unmarked/native-looking uns key.
        a = self.graphcopy(); self.pca_inplace(a,key_added='alt'); del a.uns['alt']['sctidy_kind']
        with self.assertRaises(ValueError): self.umap_inplace(a,neighbors_key='neighbors',key_added='alt',overwrite=True)

    def test_unknown_native_structure_not_destroyed(self):
        for value in [[], {'user':1}, {'params':{}, 'variance': [1], 'variance_ratio':[1]}]:
            a = self.graphcopy(); a.uns['alt'] = value
            with self.assertRaises(ValueError): self.umap_inplace(a, neighbors_key='neighbors', key_added='alt', overwrite=True)

    def test_unmarked_native_same_kind_overwrite(self):
        a = fixture()
        self.sc.pp.pca(a,n_comps=3,mask_var=None)
        self.pca_inplace(a, overwrite=True)
        self.assertEqual(a.uns['pca']['sctidy_kind'], 'pca')
        a = self.graphcopy(); del a.uns['neighbors']['sctidy_kind']
        self.neighbors_inplace(a,reduction='rep',n_neighbors=6,overwrite=True)

    def test_reserved_names(self):
        funcs = [(self.pca_inplace,{},'pca'),(self.neighbors_inplace,dict(reduction='rep',n_neighbors=5),'neighbors'),(self.umap_inplace,dict(neighbors_key='neighbors'),'umap'),(self.leiden_inplace,dict(neighbors_key='neighbors'),'leiden')]
        for func, kw, kind in funcs:
            # key_added=None is the cluster_leiden default (scanpy_leiden_res_<r>), not invalid.
            for key in ['', ' ', 'a b'] + ([] if kind == 'leiden' else [None]) + ['log1p', 'hvg', 'sctidy'] + list({'pca','umap','neighbors'}-{kind}):
                with self.subTest(func=func,key=key), self.assertRaises(ValueError): func(self.graphcopy(),key_added=key,overwrite=True,**kw)

    def test_strict_bool_and_random_state_all_operations(self):
        funcs = [(self.pca_inplace,{}),(self.neighbors_inplace,dict(reduction='rep',n_neighbors=5)),(self.umap_inplace,dict(neighbors_key='neighbors')),(self.leiden_inplace,dict(neighbors_key='neighbors'))]
        for func,kw in funcs:
            for name,values in [('overwrite',[1,'yes',None]),('inplace',[1,None]),('random_seed',[True,None,-1,2**32,0.5,np.random.RandomState(0)])]:
                for value in values:
                    with self.subTest(func=func,name=name,value=value), self.assertRaises(ValueError): func(self.graphcopy(),**{**kw,name:value})
        a = fixture(); self.pca_inplace(a, random_seed=np.uint32(2**32-1))

    def test_graph_schema_missing_refs_and_metadata(self):
        mutations = [lambda a:a.uns.pop('neighbors'), lambda a:a.uns.__setitem__('neighbors',[]), lambda a:a.uns['neighbors'].pop('distances_key'), lambda a:a.uns['neighbors'].__setitem__('connectivities_key','absent'), lambda a:a.uns['neighbors'].__setitem__('distances_key','connectivities')]
        for mutate in mutations:
            for func in (self.umap_inplace,self.leiden_inplace):
                a=self.graphcopy();mutate(a);old=snapshot(a)
                with self.assertRaises(ValueError):func(a,neighbors_key='neighbors')
                unchanged(self,a,old)
        for value in [None,{}, {'method':'gauss'}]:
            a=self.graphcopy();a.uns['neighbors']['params']=value
            with self.assertRaisesRegex(ValueError,'method'):
                self.umap_inplace(a,neighbors_key='neighbors')

    def test_graph_schema_negative_nan_empty_dense_wrong_shape_asymmetric(self):
        for key in ['distances','connectivities']:
            for bad in ['negative','nan','dense','shape'] + (['empty','asymmetric'] if key=='connectivities' else []):
                a=self.graphcopy()
                if bad=='negative':a.obsp[key].data[0]=-1
                if bad=='nan':a.obsp[key].data[0]=np.nan
                if bad=='empty':a.obsp[key]=sparse.csr_matrix((24,24))
                if bad=='dense':a.obsp[key]=a.obsp[key].toarray()
                if bad=='shape':a._obsp[key]=sparse.eye(3,format='csr')
                if bad=='asymmetric':a.obsp[key]=sparse.triu(a.obsp[key],format='csr')
                for func in (self.umap_inplace,self.leiden_inplace):
                    with self.subTest(key=key,bad=bad,func=func), self.assertRaises(ValueError):func(a,neighbors_key='neighbors')

    def test_isolated_and_disconnected_graphs(self):
        a=self.graphcopy(); g=a.obsp['connectivities'].tolil();g[0,:]=0;g[:,0]=0
        a.obsp['connectivities']=g.tocsr()
        self.umap_inplace(a,neighbors_key='neighbors');self.leiden_inplace(a,neighbors_key='neighbors')
        self.assertTrue(np.isfinite(a.obsm['X_umap']).all());self.assertFalse(a.obs.scanpy_leiden_res_1_0.isna().any())

    def test_unknown_audit_keys_and_other_history_preserved(self):
        a=fixture(); a.uns['sctidy']['dimensionality']={'custom':{'v':[1]},'run_pca':{'user':[2]}}
        self.pca_inplace(a);self.pca_inplace(a,overwrite=True)
        root=a.uns['sctidy']
        self.assertEqual(root['pseudobulk'],{'keep':[1]});self.assertEqual(root['scanpy_workflow'],{'keep':[2]})
        self.assertEqual(root['dimensionality']['run_pca']['user'],[2])
        self.assertEqual(root['dimensionality']['custom'],{'v':[1]})

    def test_malformed_audit_nodes_fail_before_compute(self):
        for root in [[], {'dimensionality':[]}, {'dimensionality':{'run_pca':[]}}, {'dimensionality':{'cluster_leiden':None}}]:
            a=fixture();a.uns['sctidy']=root;old=snapshot(a)
            with patch.object(self.sc.pp,'pca',side_effect=AssertionError('should not calculate')), self.assertRaises(ValueError):self.pca_inplace(a)
            unchanged(self,a,old)

    def test_duplicate_ids_columns_and_backed(self):
        for axis in ['obs','var']:
            for mode in ['id','col']:
                a=fixture();frame=getattr(a,axis)
                if mode=='id':frame.index=['same']*len(frame)
                else:
                    frame['duplicate']=1; cols=list(frame.columns);cols[-1]=cols[0];frame.columns=cols
                with self.assertRaises(ValueError):self.pca_inplace(a)
        with tempfile.TemporaryDirectory() as td:
            a=ad.AnnData(np.eye(6));a.write_h5ad(Path(td)/'a.h5ad');b=ad.read_h5ad(Path(td)/'a.h5ad',backed='r')
            try:
                with self.assertRaisesRegex(ValueError,'backed'):self.pca_inplace(b,inplace=False)
            finally:b.file.close()

    def test_view_copy_nested_metadata_isolation(self):
        for view in (False,True):
            a=fixture(); x=a[:,:] if view else a;old=snapshot(a)
            if view:
                with self.assertRaisesRegex(ValueError,'view'):self.pca_inplace(x)
            b=d.run_pca(x,source='X',n_comps=3)
            self.assertFalse(b.is_view);self.assertIsNot(b,x)
            b.obs.iloc[0]['nested']['v'].append(9);b.var.iloc[0]['nested']['v'].append(9)
            b.raw.var.iloc[0]['nested']['v'].append(9);b.obsm['frame'].iloc[0,0]['x'].append(9)
            b.uns['user']['keep'].append(9)
            unchanged(self,a,old)

    def test_metadata_copy_failure_no_partial_commit(self):
        a=fixture();old=snapshot(a)
        with patch.object(d,'_copy_metadata',side_effect=TypeError('copy failed')),self.assertRaises(TypeError):self.pca_inplace(a)
        unchanged(self,a,old)
        with patch.object(d,'deepcopy',side_effect=TypeError('uns failed')),self.assertRaises(TypeError):self.pca_inplace(a)
        unchanged(self,a,old)

    def test_backend_failures_no_partial_commit_all_operations(self):
        cases=[(self.pca_inplace,{},self.sc.pp,'pca'),(self.neighbors_inplace,dict(reduction='rep',n_neighbors=5),self.sc.pp,'neighbors'),(self.umap_inplace,dict(neighbors_key='neighbors'),self.sc.tl,'umap'),(self.leiden_inplace,dict(neighbors_key='neighbors'),self.sc.tl,'leiden')]
        for func,kw,module,name in cases:
            a=self.graphcopy();old=snapshot(a)
            with patch.object(module,name,side_effect=RuntimeError('backend failure')),self.assertRaises(RuntimeError):func(a,overwrite=True,**kw)
            unchanged(self,a,old)

    def test_invalid_results_no_partial_commit(self):
        cases=[(self.pca_inplace,{},self.sc.pp,'pca','obsm','X_pca'),(self.neighbors_inplace,dict(reduction='rep',n_neighbors=5),self.sc.pp,'neighbors','obsp','connectivities'),(self.umap_inplace,dict(neighbors_key='neighbors'),self.sc.tl,'umap','obsm','X_umap')]
        for func,kw,module,name,axis,key in cases:
            native=getattr(module,name)
            def bad(temp,*args,**kwargs):
                native(temp,*args,**kwargs)
                value=getattr(temp,axis)[key]
                if sparse.issparse(value):value.data[0]=np.nan
                else:value[0,0]=np.nan
            a=self.graphcopy();old=snapshot(a)
            with patch.object(module,name,side_effect=bad),self.assertRaises(ValueError):func(a,overwrite=True,**kw)
            unchanged(self,a,old)

    def test_upstream_warn_preserves_downstream(self):
        a=fixture();self.pca_inplace(a)
        self.neighbors_inplace(a,reduction='pca',n_neighbors=5)
        self.umap_inplace(a,neighbors_key='neighbors');self.leiden_inplace(a,neighbors_key='neighbors')
        emb=a.obsm['X_umap'].copy();labels=a.obs.scanpy_leiden_res_1_0.copy();graph=a.obsp['connectivities'].copy()
        with self.assertWarnsRegex(UserWarning,'reassess'):self.pca_inplace(a,overwrite=True)
        np.testing.assert_array_equal(emb,a.obsm['X_umap']);matrix_equal(graph,a.obsp['connectivities']);pd.testing.assert_series_equal(labels,a.obs.scanpy_leiden_res_1_0)

    def test_all_operations_default_copy_and_explicit_inplace(self):
        cases = [
            (d.run_pca, dict(source='X', n_comps=3), 'obsm', 'X_pca'),
            (d.build_neighbors, dict(route='scanpy', reduction='rep', n_neighbors=5), 'obsp', 'connectivities'),
            (d.run_scanpy_umap, dict(neighbors_key='neighbors'), 'obsm', 'X_umap'),
            (gc._cluster_leiden, dict(neighbors_key='neighbors'), 'obs', 'scanpy_leiden_res_1_0'),
        ]
        for func, kw, axis, key in cases:
            with self.subTest(operation=func.__name__):
                a = self.graphcopy() if func in (d.run_scanpy_umap, gc._cluster_leiden) else fixture()
                old = copy.deepcopy(a)
                b = func(a, **kw)  # Exercise the actual production default.
                self.assertIsNot(a, b)
                unchanged(self, a, old)
                self.assertNotIn(key, getattr(a, axis))
                self.assertIn(key, getattr(b, axis))
                inplace = copy.deepcopy(a)
                self.assertIs(func(inplace, inplace=True, **kw), inplace)
                left, right = getattr(b, axis)[key], getattr(inplace, axis)[key]
                if axis == 'obs':
                    pd.testing.assert_series_equal(left, right)
                else:
                    matrix_equal(left, right)
                b.obs.iloc[0]['nested']['v'].append(99)
                b.var.iloc[0]['nested']['v'].append(99)
                b.raw.var.iloc[0]['nested']['v'].append(99)
                b.obsm['frame'].iloc[0, 0]['x'].append(99)
                b.uns['user']['keep'].append(99)
                unchanged(self, a, old)

    def test_actual_uncopyable_metadata_failure(self):
        class Bad:
            def __deepcopy__(self,memo):raise RuntimeError('ordinary copy failure')
        a=fixture();a.obs['bad']=[Bad()]*a.n_obs
        before_x=a.X.copy();before_keys=set(a.uns)
        with self.assertRaisesRegex(TypeError,'cannot deepcopy'):self.pca_inplace(a)
        matrix_equal(a.X,before_x);self.assertEqual(set(a.uns),before_keys)
        self.assertNotIn('X_pca',a.obsm);self.assertNotIn('PCs',a.varm)

    def test_candidate_failure_after_each_real_backend(self):
        cases=[(self.pca_inplace,{}),(self.neighbors_inplace,dict(reduction='rep',n_neighbors=5)),(self.umap_inplace,dict(neighbors_key='neighbors')),(self.leiden_inplace,dict(neighbors_key='neighbors'))]
        for func,kw in cases:
            a=self.graphcopy();old=snapshot(a)
            with patch.object(d,'_copy_metadata',side_effect=TypeError('candidate failure')),self.assertRaises(TypeError):func(a,overwrite=True,**kw)
            unchanged(self,a,old)

    def test_umap_leiden_no_graph_densification(self):
        a=self.graphcopy()
        with patch.object(sparse.csr_matrix,'toarray',side_effect=AssertionError('densify')),patch.object(sparse.csc_matrix,'toarray',side_effect=AssertionError('densify')):
            self.umap_inplace(a,neighbors_key='neighbors')
            self.leiden_inplace(a,neighbors_key='neighbors')

    def test_umap_temp_has_no_source_or_embedding(self):
        native=self.sc.tl.umap
        def check(temp,*args,**kw):
            self.assertIsNone(temp.X);self.assertEqual(len(temp.obsm),0)
            self.assertEqual(set(temp.obsp),{'distances','connectivities'})
            self.assertEqual(set(temp.uns),{'neighbors'})
            return native(temp,*args,**kw)
        with patch.object(self.sc.tl,'umap',side_effect=check):self.umap_inplace(self.graphcopy(),neighbors_key='neighbors')

    def test_neighbors_temp_only_required_embedding(self):
        native=self.sc.pp.neighbors
        def check(temp,*args,**kw):
            self.assertIsNone(temp.X);self.assertEqual(set(temp.obsm),{'rep'})
            self.assertEqual(len(temp.layers),0);self.assertIsNone(temp.raw)
            self.assertEqual(len(temp.obs.columns),0);self.assertEqual(len(temp.var.columns),0)
            return native(temp,*args,**kw)
        with patch.object(self.sc.pp,'neighbors',side_effect=check):self.neighbors_inplace(fixture(),reduction='rep',n_neighbors=5)

    def test_external_native_neighbors_schema_accepted(self):
        a=fixture();self.sc.pp.neighbors(a,use_rep='rep',n_neighbors=5)
        self.umap_inplace(a,neighbors_key='neighbors');self.leiden_inplace(a,neighbors_key='neighbors')
        self.assertIn('X_umap',a.obsm)

    def test_explicit_custom_neighbors_consumed_by_both(self):
        a=fixture();self.neighbors_inplace(a,reduction='rep',n_neighbors=5,key_added='graph_alt')
        self.umap_inplace(a,neighbors_key='graph_alt',key_added='map_alt')
        self.leiden_inplace(a,neighbors_key='graph_alt',key_added='partition_alt')
        self.assertNotIn('neighbors',a.uns);self.assertNotIn('X_umap',a.obsm)
        self.assertEqual(a.uns['map_alt']['params']['neighbors_key'],'graph_alt')
        self.assertEqual(a.uns['partition_alt']['params']['neighbors_key'],'graph_alt')

    def test_neighbors_use_all_dimensions_when_npcs_none(self):
        a=fixture();ref=ad.AnnData(X=None,shape=a.shape);ref.obsm['rep']=a.obsm['rep'].copy()
        self.sc.pp.neighbors(ref,use_rep='rep',n_neighbors=5,random_state=0)
        self.neighbors_inplace(a,reduction='rep',n_neighbors=5,n_pcs=None)
        reference=ref.obsp['distances'].copy();reference.sort_indices()
        matrix_equal(a.obsp['distances'],reference)
        self.assertIsNone(a.uns['neighbors']['params']['n_pcs'])

    def test_numeric_unsigned_duplicates_cast_before_sum(self):
        a=fixture();x=sparse.csr_matrix((np.array([250,250,10],dtype=np.uint8),np.array([0,0,1]),np.array([0,3]+[3]*23)),shape=a.shape)
        a.X=x;self.pca_inplace(a)
        self.assertEqual(a.X.data.tolist(),[250,250,10])
        self.assertTrue(np.isfinite(a.uns['pca']['variance']).all())

    def test_h5ad_roundtrip_full_native_chain(self):
        a=ad.AnnData(np.random.default_rng(41).normal(size=(40,20)))
        self.pca_inplace(a);self.neighbors_inplace(a,reduction='pca',n_neighbors=6)
        self.umap_inplace(a,neighbors_key='neighbors');self.leiden_inplace(a,neighbors_key='neighbors')
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'chain.h5ad';a.write_h5ad(path);b=ad.read_h5ad(path)
        np.testing.assert_array_equal(a.obsm['X_umap'],b.obsm['X_umap']);matrix_equal(a.obsp['connectivities'],b.obsp['connectivities'])
        pd.testing.assert_series_equal(a.obs.scanpy_leiden_res_1_0,b.obs.scanpy_leiden_res_1_0)
        self.assertIsNone(b.uns['sctidy']['dimensionality']['run_pca']['mask_var'])
        self.assertEqual(b.uns['umap']['sctidy_kind'],'umap')


if __name__ == '__main__':
    unittest.main()
