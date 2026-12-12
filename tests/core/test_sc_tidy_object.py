import unittest
import anndata as ad
import numpy as np
import pandas as pd
from sctidy.core.tidy_object import sctidy_object

def fixture():
    return ad.AnnData(np.eye(3), obs=pd.DataFrame({'group':pd.Categorical(['b',None,'b'],categories=['a','b','unused'],ordered=True),'label':['x',None,'y']}, index=['c1','c2','c3']), var=pd.DataFrame(index=['g1','g2','g3']))

class TestSctidyObject(unittest.TestCase):
    def test_copy_categories_and_identity_detachment(self):
        a=fixture(); obj=sctidy_object(a); out=obj.set_idents('group')
        self.assertNotIn('sctidy',a.uns)
        self.assertEqual(out.idents.cat.categories.tolist(),['a','b','unused'])
        self.assertTrue(out.idents.cat.ordered); self.assertTrue(out.idents.isna().iloc[1])
        out.idents.iloc[0]='a'; self.assertEqual(out.meta.group.iloc[0],'b')

    def test_invalid_levels_and_atomic_registry(self):
        a=fixture(); a.uns['sctidy']={'defaults':[]}; obj=sctidy_object(a,validate=False)
        before=a.obs.copy(deep=True)
        with self.assertRaises(ValueError): obj.set_idents('label',inplace=True)
        pd.testing.assert_frame_equal(before,a.obs)
        clean=sctidy_object(fixture())
        with self.assertRaises(ValueError): clean.set_idents('group',levels=['a'],inplace=True)
        with self.assertRaises(TypeError): clean.set_idents('group',ordered=1)

    def test_sources_reductions_and_strict_positions(self):
        a=fixture(); obj=sctidy_object(a).set_default_source('X')
        self.assertEqual(obj.adata.uns['sctidy']['schema_version'],'1.0')
        obj.adata.obsm['X_pca']=np.ones((3,2)); obj.adata.uns['sctidy']['reductions']={'pca':'X_pca'}
        self.assertEqual(obj.embedding('pca').shape,(3,3))
        obj.adata.uns['sctidy']['sources']['layer:gone']={'kind':'counts'}
        with self.assertRaisesRegex(ValueError,'physical'): obj.validate(strict=True)

    def test_reduction_entries_and_identity_edges(self):
        a=fixture(); a.obsm['X_umap']=np.ones((3,2)); a.uns['sctidy']={'schema_version':'1.0','sources':{'X':{'kind':'unknown'}},'reductions':{'umap':{'key':'X_umap','source':'unknown','method':'unknown','n_dims':2}},'defaults':{}}
        obj=sctidy_object(a); self.assertEqual(obj.embedding('umap').shape,(3,3))
        obj.validate(strict=True)
        with self.assertRaises(TypeError): obj.set_idents('label',levels='xy')
        a.obsm['X_X']=np.ones((3,2)); a.obsm['X']=np.ones((3,2)); a.uns['sctidy']['reductions']={'X':'X_X'}
        self.assertEqual(sctidy_object(a).embedding('X').shape,(3,3))

    def test_defaults_kinds_and_identity_validation(self):
        a=fixture(); a.uns['sctidy']={'schema_version':'1.0','sources':{'X':{'kind':'log1p_normalized'}}}
        obj=sctidy_object(a).set_idents('group').set_default_source('X')
        self.assertEqual(obj.adata.uns['sctidy']['sources']['X']['kind'],'log1p_normalized')
        obj.validate(strict=True)
        for label in ('', '   '):
            a.obs['bad']=[label,'x','y']
            with self.assertRaises(ValueError): sctidy_object(a).set_idents('bad')
        a.obs['number']=[1,2,3]
        with self.assertRaises(TypeError): sctidy_object(a).set_idents('number')
        a.obs['number']=pd.Categorical([1,2,1],categories=[2,1,3],ordered=True)
        self.assertEqual(sctidy_object(a).set_idents('number').idents.cat.categories.tolist(),[2,1,3])
        b=obj.adata; b.obsm['X_umap']=np.ones((3,2)); b.obsm['X_X_umap']=np.zeros((3,2))
        b.uns['sctidy']['reductions']={'umap':{'key':'X_umap','source':'unknown','method':'unknown','n_dims':2},'X_umap':'X_X_umap'}
        self.assertEqual(obj.embedding('X_umap').iloc[0,1],1)
        for value in (1,[],{}):
            with self.assertRaises(TypeError): obj.embedding(value)
        b.uns['sctidy']['reductions']['umap']['n_dims']=3
        with self.assertRaises(ValueError): obj.validate(strict=True)
        b.uns['sctidy']['reductions']['umap']['n_dims']=2
        b.uns['sctidy']['reductions']['umap']['source']='layer:missing'
        with self.assertRaises(ValueError): obj.validate(strict=True)
        b.uns['sctidy']['reductions']['umap']['source']='unknown'
        b.obs['group']=b.obs['group'].astype(object)
        with self.assertRaises(ValueError): obj.validate(strict=True)

    def test_results_deepcopy_and_raw_presence(self):
        a=fixture(); obj=sctidy_object(a); a.uns['sctidy']={'analyses':{'x':{'n':[1]}}}
        value=obj.results('x'); value['n'].append(2); self.assertEqual(a.uns['sctidy']['analyses']['x']['n'],[1])
        with self.assertRaisesRegex(ValueError,'physical'): obj.set_default_source('raw')

    def test_anndata_attributes_are_forwarded(self):
        a=fixture(); obj=sctidy_object(a)
        self.assertEqual((obj.n_obs,obj.n_vars,obj.shape,obj.is_view),(3,3,(3,3),False))
        self.assertIs(obj.obs,a.obs); self.assertIs(obj.var,a.var); self.assertIs(obj.X,a.X)
        self.assertEqual(list(obj.obs_names),['c1','c2','c3'])
        obj.layers['counts']=np.ones((3,3)); self.assertIn('counts',a.layers)
        obj.obs['score']=[1.,2.,3.]; self.assertEqual(a.obs['score'].tolist(),[1.,2.,3.])
        obj.obs_names=['d1','d2','d3']; self.assertEqual(list(a.obs_names),['d1','d2','d3'])
        with self.assertRaises(AttributeError): obj.n_obs=5
