"""Task3 synthetic Harmony contract; no real datasets."""
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch
import tempfile
from pathlib import Path
import unittest
import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from sctidy.core.tidy_object import sctidy_object
from sctidy.integration.harmony import run_harmony


def fixture(n=90):
    rng = np.random.default_rng(8)
    a = ad.AnnData(rng.poisson(3, (n, 12)).astype(float),
                   obs=pd.DataFrame({'batch': [i % 2 for i in range(n)]},
                                    index=[f'c{i}' for i in range(n)]),
                   var=pd.DataFrame(index=[f'g{i}' for i in range(12)]))
    a.obsm['X_pca'] = rng.normal(size=(n, 5)) + 2
    a.layers['spliced'] = a.X.copy(); a.layers['unspliced'] = a.X.copy()
    a.raw = a.copy()
    return a


def backend(x, meta, keys, **kwargs):
    return SimpleNamespace(Z_corr=x.copy() + .1)


class HarmonyTests(unittest.TestCase):
    def test_alias_copy_isolation(self):
        a = fixture(); a.obs['nested'] = [{'x': [1]} for _ in range(a.n_obs)]
        a.var['nested'] = [{'x': [1]} for _ in range(a.n_vars)]
        a.uns['nested'] = {'x': np.array([1])}
        with patch('sctidy._vendor.harmony.harmony.run_harmony', side_effect=backend):
            b = run_harmony(a, batch_column='batch')
        self.assertIsNot(a,b)
        self.assertNotIn('X_pca_harmony', a.obsm)
        b.obs.iloc[0]['nested']['x'].append(2)
        b.var.iloc[0]['nested']['x'].append(2)
        b.uns['nested']['x'][0] = 4
        # Matrices are shared read-only (slot-level sharing): writing through the result raises.
        for write in (lambda: b.obsm['X_pca'].__setitem__((0, 0), -1),
                      lambda: b.X.__setitem__((0, 0), -1),
                      lambda: b.layers['spliced'].__setitem__((0, 0), -1)):
            with self.assertRaisesRegex(ValueError, 'read-only'):
                write()
        self.assertEqual(a.obs.iloc[0]['nested'], {'x':[1]})
        self.assertEqual(a.var.iloc[0]['nested'], {'x':[1]})
        self.assertEqual(a.uns['nested']['x'][0], 1)
        self.assertGreaterEqual(a.X[0,0], 0)
        self.assertGreaterEqual(a.layers['spliced'][0,0], 0)
        self.assertGreater(a.obsm['X_pca'][0,0], 0)

    def test_wrapper_and_inplace(self):
        for wrapped in (False, True):
            a=fixture(); obj=sctidy_object(a) if wrapped else a
            with patch('sctidy._vendor.harmony.harmony.run_harmony', side_effect=backend):
                b=run_harmony(obj,batch_column='batch')
                c=run_harmony(obj,batch_column='batch',inplace=True)
            self.assertIs(c,obj); self.assertIsInstance(b,type(obj))
            if wrapped:
                with patch('sctidy.integration.harmony.run_harmony', return_value='delegated') as m:
                    self.assertEqual(obj.run_harmony(batch_column='batch'),'delegated')
                    self.assertIs(m.call_args.args[0], obj)

    def test_view_and_backed(self):
        a=fixture(); v=a[:60]
        with patch('sctidy._vendor.harmony.harmony.run_harmony', side_effect=backend):
            self.assertFalse(run_harmony(v,batch_column='batch',n_clusters=2).is_view)
        with self.assertRaises(ValueError): run_harmony(v,batch_column='batch',inplace=True)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'a.h5ad'; a.write_h5ad(p); b=ad.read_h5ad(p,backed='r')
            try:
                with self.assertRaises(ValueError): run_harmony(b,batch_column='batch')
            finally: b.file.close()

    def test_options(self):
        bad=[{'random_seed':True},{'random_seed':-1},{'random_seed':2**32},
             {'inplace':1},{'overwrite':1},{'n_clusters':1},{'n_clusters':91},
             {'n_clusters':True},{'theta':-1},{'lamb':0},{'sigma':False},
             {'sigma':float('inf')},{'max_iter_harmony':0},{'max_iter_kmeans':True},
             {'epsilon_cluster':0},{'epsilon_harmony':float('nan')},
             {'theta':[1,2]}, {'key_added':''}]
        for kw in bad:
            with self.subTest(kw=kw), self.assertRaises((ValueError,TypeError)):
                run_harmony(fixture(),batch_column='batch',**kw)
        with self.assertRaisesRegex(ValueError,'n_clusters'):
            run_harmony(fixture(10),batch_column='batch')

    def test_bad_batch_ids(self):
        cases=[[None]*90, ['']*90, [1]*90, [float('inf')]*90,
               [True,False]*45, [1,'1']*45]
        for values in cases:
            a=fixture(); a.obs['batch']=values
            with self.subTest(values=values[:2]), self.assertRaises((ValueError,TypeError)):
                run_harmony(a,batch_column='batch')
        for change in ('missing','duplicate','ids'):
            a=fixture()
            if change=='missing': del a.obs['batch']
            if change=='duplicate': a.obs=pd.concat([a.obs,a.obs],axis=1)
            if change=='ids': a.obs_names=['same']*90
            with self.assertRaises(ValueError): run_harmony(a,batch_column='batch')

    def test_numeric_and_category_batch(self):
        for values in ([1,2]*45, pd.Categorical(['a','b']*45,categories=['a','b','unused'])):
            a=fixture(); a.obs['batch']=values; before=a.obs.copy()
            def inspect(x,m,k,**kw):
                self.assertEqual(m[k].nunique().iloc[0],2)
                self.assertEqual(x.shape,(5,90))
                m.iloc[0,0]='changed'; x[:]=3
                return SimpleNamespace(Z_corr=np.ones((5,90)))
            original=a.obsm['X_pca'].copy()
            with patch('sctidy._vendor.harmony.harmony.run_harmony',side_effect=inspect):
                run_harmony(a,batch_column='batch',inplace=True)
            pd.testing.assert_frame_equal(a.obs,before)
            np.testing.assert_array_equal(a.obsm['X_pca'],original)

    def test_representation(self):
        for rep in (np.full((90,5),np.nan), np.full((90,5),np.inf),
                    np.zeros((90,5)), np.ones((90,5),dtype=bool),
                    np.full((90,5),'x'), sparse.csr_matrix(np.ones((90,5)))):
            a=fixture(); a.obsm['bad']=rep
            with self.subTest(dtype=rep.dtype), self.assertRaises((ValueError,TypeError)):
                run_harmony(a,batch_column='batch',reduction='bad')
        a=fixture(); a.obsm['df']=pd.DataFrame(a.obsm['X_pca'],index=a.obs_names,columns=list('abcde'))
        with patch('sctidy._vendor.harmony.harmony.run_harmony',side_effect=backend):
            self.assertEqual(run_harmony(a,batch_column='batch',reduction='df').obsm['X_pca_harmony'].shape,(90,5))

    def test_collisions(self):
        for kind in ('source','pca','umap','registry','graph','dimensionality','existing'):
            a=fixture(); key='output'
            if kind=='source': key='X_pca'
            if kind=='pca': key='X_other'; a.uns['other']={'variance':np.ones(5),'variance_ratio':np.ones(5),'params':{}}
            if kind=='umap': key='X_umap'
            if kind=='registry': a.uns['sctidy']={'reductions':{'r':{'key':key}}}
            if kind=='graph': a.uns['neighbors']={'params':{'use_rep':key},'connectivities_key':'c','distances_key':'d'}
            if kind=='dimensionality': a.uns['sctidy']={'dimensionality':{'run_pca':{'key_added':'output'}}}; key='X_output'
            if kind=='existing': a.obsm[key]=np.ones((90,2))
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                run_harmony(a,batch_column='batch',key_added=key,overwrite=kind!='existing')
        a=fixture(); a.obsm['output']=np.ones((90,2))
        with patch('sctidy._vendor.harmony.harmony.run_harmony',side_effect=backend):
            run_harmony(a,batch_column='batch',key_added='output',overwrite=True,inplace=True)
        self.assertEqual(a.obsm['output'].shape,(90,5))

    def test_atomic_backend_failures(self):
        for result in (RuntimeError('backend broke'), SimpleNamespace(),
                       SimpleNamespace(Z_corr=np.ones((90,5))),
                       SimpleNamespace(Z_corr=np.full((5,90),np.nan)),
                       SimpleNamespace(Z_corr=np.ones((5,90),dtype=complex))):
            a=fixture(); before=deepcopy(a.uns); original=a.obsm['X_pca'].copy()
            with patch('sctidy._vendor.harmony.harmony.run_harmony',side_effect=result if isinstance(result,Exception) else None,return_value=result):
                with self.assertRaises((RuntimeError,ValueError)):
                    run_harmony(a,batch_column='batch',inplace=True)
            self.assertEqual(a.uns,before); self.assertEqual(list(a.obsm),['X_pca'])
            np.testing.assert_array_equal(a.obsm['X_pca'],original)

    def test_real_backend_roundtrip_downstream(self):
        from sctidy.pp.dimensionality import build_neighbors, run_scanpy_umap
        a=fixture(); original=a.copy()
        b=run_harmony(a,batch_column='batch',n_clusters=3,max_iter_harmony=3)
        c=run_harmony(a,batch_column='batch',n_clusters=3,max_iter_harmony=3)
        np.testing.assert_allclose(b.obsm['X_pca_harmony'],c.obsm['X_pca_harmony'],atol=1e-8)
        for x,y in ((a.X,b.X),(a.raw.X,b.raw.X),(a.obsm['X_pca'],b.obsm['X_pca'])):
            np.testing.assert_array_equal(x,y)
        for key in a.layers: np.testing.assert_array_equal(a.layers[key],b.layers[key])
        pd.testing.assert_frame_equal(a.obs,b.obs); pd.testing.assert_frame_equal(a.var,b.var)
        b=build_neighbors(b, route='scanpy',reduction='pca_harmony',key_added='harmony_neighbors',n_neighbors=8)
        b=run_scanpy_umap(b,neighbors_key='harmony_neighbors',key_added='harmony_umap')
        graph=b.obsp['harmony_neighbors_connectivities'].copy(); umap=b.obsm['X_harmony_umap'].copy()
        b=run_harmony(b,batch_column='batch',n_clusters=3,max_iter_harmony=2,key_added='X_harmony_second')
        np.testing.assert_array_equal(b.obsp['harmony_neighbors_connectivities'].toarray(),graph.toarray())
        np.testing.assert_array_equal(b.obsm['X_harmony_umap'],umap)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'h.h5ad'; b.write_h5ad(p); r=ad.read_h5ad(p)
            self.assertEqual(r.uns['sctidy']['integration']['run_harmony']['backend_version'],'0.0.10')
            np.testing.assert_array_equal(r.obsm['X_pca_harmony'],b.obsm['X_pca_harmony'])
        np.testing.assert_array_equal(a.X,original.X)

    def test_metadata_and_dimension_boundaries(self):
        for root in ('invalid', {'integration': []}, {'integration': {'run_harmony': []}},
                     {'reductions': []}, {'dimensionality': []}):
            a=fixture(); a.uns['sctidy']=root
            with self.subTest(root=root), patch('sctidy._vendor.harmony.harmony.run_harmony') as m:
                with self.assertRaises(ValueError): run_harmony(a,batch_column='batch',inplace=True)
                m.assert_not_called()
        for rep in (np.empty((90,0)), pd.DataFrame(np.ones((90,2)),index=fixture().obs_names)):
            a=fixture(); a.obsm['bad']=rep
            with self.assertRaises(ValueError): run_harmony(a,batch_column='batch',reduction='bad')
        a=fixture(0)
        with self.assertRaises(ValueError): run_harmony(a,batch_column='batch')
        a=fixture(); a.var_names=['dup']*a.n_vars
        with self.assertRaises(ValueError): run_harmony(a,batch_column='batch')

    def test_backend_rng_and_raw_metadata_isolation(self):
        a=fixture(); a.raw.var['nested']=[{'x':[1]} for _ in range(a.n_vars)]
        state=np.random.get_state()
        def mutating_backend(x,m,k,**kw):
            np.random.seed(999); return backend(x,m,k,**kw)
        with patch('sctidy._vendor.harmony.harmony.run_harmony',side_effect=mutating_backend):
            b=run_harmony(a,batch_column='batch',theta=0,lamb=1)
        after=np.random.get_state()
        self.assertEqual(state[0],after[0]); np.testing.assert_array_equal(state[1],after[1])
        self.assertEqual(state[2:],after[2:])
        b.raw.var.iloc[0]['nested']['x'].append(2)
        self.assertEqual(a.raw.var.iloc[0]['nested'],{'x':[1]})

    def test_backend_version_and_raised_mutation(self):
        a=fixture(); original=a.obsm['X_pca'].copy(); obs=a.obs.copy()
        with patch('sctidy.integration.harmony.UPSTREAM_VERSION','unknown'):
            with self.assertRaisesRegex(ValueError,'0.0.10'): run_harmony(a,batch_column='batch')
        def broken(x,m,k,**kw):
            x[:]=0; m.iloc[0,0]='changed'; np.random.seed(999)
            raise RuntimeError('deliberate')
        state=np.random.get_state()
        with patch('sctidy._vendor.harmony.harmony.run_harmony',side_effect=broken):
            with self.assertRaises(RuntimeError): run_harmony(a,batch_column='batch',inplace=True)
        np.testing.assert_array_equal(a.obsm['X_pca'],original)
        pd.testing.assert_frame_equal(a.obs,obs)
        self.assertNotIn('sctidy',a.uns)
        np.testing.assert_array_equal(state[1],np.random.get_state()[1])

    def test_small_explicit_and_no_automatic_pca(self):
        a=fixture(10)
        b=run_harmony(a,batch_column='batch',n_clusters=2,max_iter_harmony=2)
        self.assertEqual(b.obsm['X_pca_harmony'].shape,(10,5))
        del a.obsm['X_pca']
        with self.assertRaisesRegex(KeyError,'unknown reduction'): run_harmony(a,batch_column='batch',n_clusters=2)
        self.assertEqual(list(a.obsm),[])

    def test_native_scanpy_custom_pca_is_protected(self):
        import scanpy as sc
        a = fixture(24)
        sc.pp.pca(a, n_comps=3, key_added='native_pca', random_state=5)
        scores = a.obsm['native_pca'].copy()
        loadings = a.varm['native_pca'].copy()
        variance = a.uns['native_pca']['variance'].copy()
        with self.assertRaisesRegex(ValueError, 'protected'):
            run_harmony(a, batch_column='batch', key_added='native_pca',
                        overwrite=True, inplace=True, n_clusters=2)
        np.testing.assert_array_equal(a.obsm['native_pca'], scores)
        np.testing.assert_array_equal(a.varm['native_pca'], loadings)
        np.testing.assert_array_equal(a.uns['native_pca']['variance'], variance)
        self.assertNotIn('sctidy', a.uns)

    def test_uns_pandas_cells_isolated_in_both_subtrees(self):
        a = fixture()
        for root in (a.uns, a.uns.setdefault('sctidy', {})):
            root['table'] = pd.DataFrame({'detail': [{'ids': ['original']} ]})
            root['series'] = pd.Series([{'ids': ['original']}], name='audit')
        with patch('sctidy._vendor.harmony.harmony.run_harmony', side_effect=backend):
            b = run_harmony(a, batch_column='batch')
        for old, new in ((a.uns, b.uns), (a.uns['sctidy'], b.uns['sctidy'])):
            new['table'].iat[0, 0]['ids'].append('edit')
            new['series'].iat[0]['ids'].append('edit')
            self.assertEqual(old['table'].iat[0, 0], {'ids': ['original']})
            self.assertEqual(old['series'].iat[0], {'ids': ['original']})

    def test_pca_physical_family_boundaries(self):
        import scanpy as sc
        from sctidy.pp.dimensionality import run_pca
        for kind in ('native_default', 'native_custom', 'sctidy_custom', 'name_only'):
            with self.subTest(kind=kind):
                a = fixture(24)
                if kind == 'native_default':
                    sc.pp.pca(a, n_comps=3, random_state=5)
                    a.obsm['source'] = np.ones((24, 4)); key = 'X_pca'
                elif kind == 'native_custom':
                    sc.pp.pca(a, n_comps=3, key_added='custom', random_state=5); key = 'custom'
                elif kind == 'sctidy_custom':
                    a = run_pca(a, source='X', n_comps=3, key_added='custom'); key = 'X_custom'
                else:
                    key = 'custom'; a.obsm[key] = np.ones((24, 3))
                    a.uns[key] = {'variance': np.ones(3), 'variance_ratio': np.ones(3)}
                kwargs = dict(batch_column='batch', reduction='source' if kind == 'native_default' else 'pca',
                              key_added=key, overwrite=True, inplace=True, n_clusters=2)
                if kind == 'name_only':
                    with patch('sctidy._vendor.harmony.harmony.run_harmony', side_effect=backend): run_harmony(a, **kwargs)
                    self.assertEqual(a.obsm[key].shape, (24, 5))
                else:
                    before = a.obsm[key].copy()
                    with self.assertRaisesRegex(ValueError, 'protected'): run_harmony(a, **kwargs)
                    np.testing.assert_array_equal(a.obsm[key], before)

    def test_uns_pandas_nested_dtype_index_and_atomicity(self):
        a = fixture()
        table = pd.DataFrame({'object': [{'series': pd.Series([['original']], dtype=object)}],
                              'category': pd.Categorical(['a'], categories=['b', 'a'], ordered=True),
                              'integer': pd.array([1], dtype='Int64')}, index=pd.Index(['row'], name='rows'))
        a.uns['nested'] = [{'table': table}]
        with patch('sctidy._vendor.harmony.harmony.run_harmony', side_effect=backend): b = run_harmony(a, batch_column='batch')
        copied = b.uns['nested'][0]['table']
        pd.testing.assert_frame_equal(table, copied)
        copied.iat[0, 0]['series'].iat[0].append('edit')
        self.assertEqual(table.iat[0, 0]['series'].iat[0], ['original'])
        original = a.obsm['X_pca'].copy()
        with patch('sctidy._vendor.harmony.harmony.run_harmony', side_effect=RuntimeError('failure')):
            with self.assertRaises(RuntimeError): run_harmony(a, batch_column='batch', inplace=True)
        self.assertIs(a.uns['nested'][0]['table'], table)
        np.testing.assert_array_equal(a.obsm['X_pca'], original)
        self.assertNotIn('X_pca_harmony', a.obsm)
