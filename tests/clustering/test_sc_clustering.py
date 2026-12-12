"""Task4 synthetic workflow behavior and transaction boundaries."""
import unittest
from unittest.mock import patch
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
import anndata as ad
from scipy import sparse
from sctidy.core.tidy_object import sctidy_object
from tests.pp.test_dimensionality import unchanged


def fixture(n=30):
    rng = np.random.default_rng(44)
    a = ad.AnnData(sparse.csr_matrix(rng.poisson(3, (n, 12)).astype(float)),
        obs=pd.DataFrame({'batch': ['a','b']*(n//2),
                          'reference': pd.Categorical(['x','y']*(n//2))},
                         index=[f'c{i}' for i in range(n)]),
        var=pd.DataFrame(index=[f'g{i}' for i in range(12)]))
    a.obsm['X_pca_harmony'] = rng.normal(size=(n,5)) + 2
    a.layers['counts'] = a.X.copy()
    a.layers['spliced'] = a.X.copy(); a.layers['unspliced'] = a.X.copy()
    a.raw = a.copy()
    return a


def run(a, **kw):
    from sctidy.clustering.scanpy_clustering import _run_clustering as run_clustering
    return run_clustering(a, **dict({'resolutions': (.2,.6), 'n_neighbors': 5}, **kw))


class ClusteringTests(unittest.TestCase):
    def test_public_real_copy(self):
        from sctidy.clustering import scanpy_clustering as c
        self.assertFalse(hasattr(c, 'RunClustering'))
        a=fixture(); original=a.copy()
        b=run(a,n_pcs=3,default_resolution=.2,identity_column='selected')
        unchanged(self,a,original)
        for key in ('scanpy_leiden_res_0_2','scanpy_leiden_res_0_6','selected'):
            self.assertIsInstance(b.obs[key].dtype,pd.CategoricalDtype)
            self.assertTrue(b.obs[key].index.equals(a.obs_names))
        self.assertEqual(b.uns['sctidy']['defaults']['idents'],'selected')
        self.assertEqual(b.obsm['X_umap'].shape,(30,2))
        self.assertEqual(b.uns['neighbors']['params']['n_pcs'],3)
        np.testing.assert_array_equal(a.obsm['X_pca_harmony'],b.obsm['X_pca_harmony'])

    def test_invalid_and_collision_preflight(self):
        bad=[{'n_pcs':True},{'n_pcs':0},{'n_pcs':6},{'n_neighbors':1},
             {'n_neighbors':30},{'random_seed':True},{'random_seed':-1},
             {'random_seed':2**32},{'resolutions':[]},{'resolutions':[True]},
             {'resolutions':[.2,.2]},{'resolutions':[.2,.20000000000001]},
             {'resolutions':[float('inf')]},{'resolutions':'0.2'},
             {'default_resolution':.3,'identity_column':'selected'},
             {'default_resolution':.2},{'identity_column':'selected'},
             {'default_resolution':True,'identity_column':'selected'},
             {'min_dist':True},{'min_dist':2},{'spread':0},
             {'inplace':1},{'overwrite':1},{'neighbors_key':'umap'},
             {'umap_key':'pca_harmony','overwrite':True},
             {'neighbors_key':'same','umap_key':'same'},
             {'default_resolution':.2,'identity_column':'reference','overwrite':True}]
        for kw in bad:
            a=fixture(); old=a.copy()
            with self.subTest(kw=kw), patch('sctidy.pp.dimensionality._build_scanpy_neighbors',side_effect=AssertionError('backend before validation')):
                with self.assertRaises((ValueError,TypeError)): run(a,**kw)
            unchanged(self,a,old)

    def test_late_failures_atomic(self):
        for where in ('sctidy.clustering.graph_clusters._cluster_leiden','sctidy.pp.dimensionality.run_scanpy_umap'):
            a=fixture(); old=a.copy()
            with patch(where,side_effect=RuntimeError('late failure')):
                with self.assertRaises(RuntimeError): run(a,inplace=True)
            unchanged(self,a,old)

    def test_wrapper_identity_and_overwrite(self):
        a=fixture(); obj=sctidy_object(a).set_idents('reference',inplace=True)
        b=run(obj,resolutions=(.2,),n_neighbors=5)
        self.assertIsInstance(b,sctidy_object)
        self.assertEqual(b.adata.uns['sctidy']['defaults']['idents'],'reference')
        self.assertIs(run(obj,inplace=True),obj); self.assertIs(obj.adata,a)
        with self.assertRaises(ValueError): run(obj)
        self.assertIs(run(obj,inplace=True,overwrite=True),obj)

    def test_isolation(self):
        a=fixture()
        for frame in (a.obs,a.var,a.raw.var):
            frame['nested']=[{'v':[1]} for _ in range(len(frame))]
        a.uns['nested']=pd.DataFrame({'x':[{'v':[1]}]})
        a.uns['series']=pd.Series([{'v':[1]}])
        b=run(a)
        for frame in (b.obs,b.var,b.raw.var): frame.iloc[0]['nested']['v'].append(2)
        b.uns['nested'].iloc[0,0]['v'].append(2)
        b.uns['series'].iloc[0]['v'].append(2)
        for frame in (a.obs,a.var,a.raw.var): self.assertEqual(frame.iloc[0]['nested'],{'v':[1]})
        self.assertEqual(a.uns['nested'].iloc[0,0],{'v':[1]})
        self.assertEqual(a.uns['series'].iloc[0],{'v':[1]})

    def test_roundtrip_and_real_harmony(self):
        from sctidy.integration.harmony import run_harmony
        a=fixture(); a.obsm['X_pca']=a.obsm.pop('X_pca_harmony')
        a=run_harmony(a,batch_column='batch',n_clusters=2,max_iter_harmony=2)
        b=run(a,default_resolution=.6,identity_column='chosen')
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'result.h5ad'; b.write_h5ad(p); c=ad.read_h5ad(p)
            from pandas.testing import assert_frame_equal
            assert_frame_equal(b.obs,c.obs)
            assert_frame_equal(b.var,c.var)
            np.testing.assert_array_equal(b.X.toarray(),c.X.toarray())
            for key in b.obsp: np.testing.assert_array_equal(b.obsp[key].toarray(),c.obsp[key].toarray())
            for key in b.obsm: np.testing.assert_array_equal(b.obsm[key],c.obsm[key])
            cfg=c.uns['sctidy']['clustering']
            np.testing.assert_array_equal(cfg['resolutions'],[.2,.6])
            self.assertEqual(cfg['selected_cluster'],'scanpy_leiden_res_0_6')
            self.assertEqual(c.uns['sctidy']['defaults']['idents'],'chosen')

    def test_missing_nonfinite_and_views(self):
        for mode in ('missing','nonfinite','onecell','empty'):
            a=fixture()
            if mode=='missing': del a.obsm['X_pca_harmony']
            if mode=='nonfinite': a.obsm['X_pca_harmony'][0,0]=np.nan
            if mode=='onecell': a=a[:2].copy()
            if mode=='empty': a.obsm['X_pca_harmony']=np.empty((30,0))
            with self.subTest(mode=mode), self.assertRaises((ValueError,TypeError,KeyError)): run(a)
        with self.assertRaises(ValueError): run(fixture()[:20],inplace=True)
        self.assertFalse(run(fixture()[:20]).is_view)

    def test_dimension_count_changes_graph_from_full_source(self):
        from sctidy.pp.dimensionality import build_neighbors
        a=fixture()
        b=run(a,n_pcs=2)
        expected=build_neighbors(a, route='scanpy',reduction='pca_harmony',dims=2,n_neighbors=5)
        np.testing.assert_array_equal(b.obsp['distances'].toarray(),expected.obsp['distances'].toarray())
        full=build_neighbors(a, route='scanpy',reduction='pca_harmony',n_neighbors=5)
        self.assertFalse(np.array_equal(b.obsp['distances'].toarray(),full.obsp['distances'].toarray()))
        np.testing.assert_array_equal(b.uns['sctidy']['clustering']['dimensions'],[0,1])

    def test_later_resolution_metadata_and_commit_failure(self):
        from sctidy.clustering import graph_clusters
        from anndata._core.aligned_mapping import AlignedActual
        native=graph_clusters._cluster_leiden
        setter=AlignedActual.__setitem__
        for stage in ('second','metadata','commit'):
            a=fixture(); old=a.copy(); calls=[]
            def second(*args,**kwargs):
                calls.append(1)
                if len(calls)==2: raise RuntimeError('second resolution')
                return native(*args,**kwargs)
            def commit(mapping,key,value):
                if mapping.parent is a and key=='X_umap': raise RuntimeError('commit')
                return setter(mapping,key,value)
            target={'second':'sctidy.clustering.graph_clusters._cluster_leiden',
                    'metadata':'sctidy.clustering.scanpy_clustering._prepare_metadata',
                    'commit':'anndata._core.aligned_mapping.AlignedActual.__setitem__'}[stage]
            replacement={'second':second,'metadata':lambda *args: (_ for _ in ()).throw(RuntimeError('metadata')),
                         'commit':commit}[stage]
            with self.subTest(stage=stage), patch(target,new=replacement):
                with self.assertRaises(RuntimeError): run(a,inplace=True)
            unchanged(self,a,old)

    def test_cross_kind_and_registry_protection(self):
        cases=[('obs','neighbors'),('obsm','scanpy_leiden_res_0_2'),('layers','umap'),
               ('obsp','distances'),('obsm','X_umap')]
        for axis,key in cases:
            a=fixture()
            if axis=='obs': a.obs[key]='annotation'
            elif axis=='obsp': a.obsp[key]=sparse.eye(a.n_obs,format='csr')
            elif axis=='layers': a.layers[key]=a.X.copy()
            else: a.obsm[key]=np.ones((a.n_obs,2))
            old=a.copy()
            with self.subTest(axis=axis,key=key), self.assertRaises(ValueError): run(a,overwrite=True,inplace=True)
            unchanged(self,a,old)
        a=fixture(); a.obsm['X_custom']=a.obsm.pop('X_pca_harmony')
        with self.assertRaises(ValueError): run(a,reduction='custom',umap_key='custom',overwrite=True)
        a=fixture(); a.obs['scanpy_leiden_res_0_2']=pd.Categorical(['x']*30)
        a.uns['sctidy']={'defaults':{'idents':'scanpy_leiden_res_0_2'}}
        with self.assertRaises(ValueError): run(a,overwrite=True)

    def test_ambiguous_default_and_backed(self):
        with self.assertRaises(ValueError):
            run(fixture(),resolutions=(.2,.20000000005),default_resolution=.2,identity_column='chosen')
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'a.h5ad'; fixture().write_h5ad(p)
            a=ad.read_h5ad(p,backed='r')
            try:
                with self.assertRaises(ValueError): run(a)
            finally: a.file.close()

    def test_nested_embedding_frame_is_independent(self):
        a=fixture()
        a.obsm['metadata_frame']=pd.DataFrame({'v':[{'items':[1]} for _ in range(30)]},index=a.obs_names)
        b=run(a)
        b.obsm['metadata_frame'].iloc[0,0]['items'].append(2)
        self.assertEqual(a.obsm['metadata_frame'].iloc[0,0],{'items':[1]})
