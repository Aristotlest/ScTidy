import copy
import unittest
import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from sctidy.regulon.specificity import (
    summarize_pyscenic_auc,
    analyze_pyscenic_modules,
    select_pyscenic_candidates,
)

class SpecificityTests(unittest.TestCase):
    def setUp(self):
        self.a = pd.DataFrame({'TF(+)':[0.,2.,4.,np.nan], 'zero':[0.]*4, 'missing':[np.nan]*4}, index=['NA','c2','c3','c4'])
        self.m = pd.DataFrame({'celltype':pd.Categorical(['A','A','B','B'], categories=['B','A','unused']), 'sample_id':['s1','s2','s1','s2'], 'nested':[[{'v':1}]]*4}, index=self.a.index)

    def test_hand_oracle(self):
        out = summarize_pyscenic_auc(self.a, self.m).set_index(['regulon','cell_group'])
        self.assertEqual(out.loc[('TF(+)','A'),'mean_auc'], 1)
        self.assertEqual(out.loc[('TF(+)','B'),'mean_auc'], 4)
        self.assertEqual(out.loc[('TF(+)','B'),'n_cells_valid'], 1)
        self.assertEqual(out.loc[('TF(+)','A'),'n_samples_participating'], 2)
        self.assertEqual(out.loc[('TF(+)','B'),'n_samples_participating'], 1)
        self.assertTrue(np.isnan(out.loc[('missing','A'),'mean_auc']))
        self.assertEqual(out.loc[('zero','A'),'mean_auc'], 0)
        out = analyze_pyscenic_modules(self.a,self.m)['df']
        self.assertEqual(out.cell_group.tolist()[:2], ['A','B'])
        self.assertFalse(out.loc[1,'hc_main_eligible'])
        self.assertAlmostEqual(out.loc[0,'mean_auc_z'], -1/np.sqrt(2))
        self.assertEqual(out.loc[0,'n_comparable_samples'], 1)
        self.assertEqual(out.loc[0,'paired_consistency'], 0)
        self.assertEqual(out.loc[2,'rss_reason'], 'total_auc_zero')
        self.assertEqual(out.loc[4,'rss_reason'], 'all_auc_missing')
        expected=1-jensenshannon([0,2,4],[1,1,0])
        self.assertAlmostEqual(out.loc[0,'rss'],expected)

    def test_grid_threshold_and_absence(self):
        a=self.a.iloc[:3]; m=self.m.iloc[:3]
        grid=summarize_pyscenic_auc(a,m,level='sample',min_cells_per_sample_group=2)
        self.assertEqual(len(grid),12)
        absent=grid[(grid.cell_group=='B') & (grid['sample_id']=='s2')]
        self.assertTrue((absent.n_cells_total==0).all())
        self.assertTrue(absent.mean_auc.isna().all())
        self.assertTrue(grid.mean_auc.isna().all())

    def test_known_zero_comparable_support_vs_unknown(self):
        a = pd.DataFrame({'r': [1., 2.]}, index=['a', 'b'])
        m = pd.DataFrame({'celltype': ['A', 'B'], 'sample_id': ['s1', 's2']}, index=a.index)
        for sample_column in ['sample_id', None]:
            with self.subTest(sample_column=sample_column):
                out = summarize_pyscenic_auc(a, m, sample_column=sample_column)
                self.assertEqual(str(out.n_comparable_samples.dtype), 'Int64')
                if sample_column is None:
                    self.assertTrue(out.n_comparable_samples.isna().all())
                else:
                    self.assertEqual(out.n_comparable_samples.tolist(), [0, 0])
                self.assertTrue(out.paired_consistency.isna().all())
                self.assertTrue(out.comparable_rest_groups_min.isna().all())
                self.assertTrue(out.comparable_rest_groups_max.isna().all())

    def test_no_comparator_full_observed_sample_grid(self):
        a = pd.DataFrame({'r': [1., 2.]}, index=['a', 'b'])
        m = pd.DataFrame({'celltype': ['A', 'B'], 'sample_id': ['s1', 's2']}, index=a.index)
        grid = summarize_pyscenic_auc(a, m, level='sample').set_index(['cell_group', 'sample_id'])
        self.assertEqual(set(grid.index), {('A', 's1'), ('A', 's2'), ('B', 's1'), ('B', 's2')})
        self.assertEqual(grid.n_cells_total.tolist(), [1, 0, 0, 1])
        self.assertEqual(grid.n_cells_valid.tolist(), [1, 0, 0, 1])
        self.assertEqual(grid.sample_group_eligible.tolist(), [True, False, False, True])
        np.testing.assert_allclose(grid.mean_auc, [1., np.nan, np.nan, 2.], equal_nan=True)

    def test_zero_support_candidates_and_ineligible_groups(self):
        a = pd.DataFrame({'r': [1., 2.]}, index=['a', 'b'])
        m = pd.DataFrame({'celltype': ['A', 'B'], 'sample_id': ['s1', 's2']}, index=a.index)
        out = analyze_pyscenic_modules(a, m)['df']
        self.assertEqual(str(out.n_comparable_samples.dtype), 'Int64')
        self.assertEqual(out.n_comparable_samples.tolist(), [0, 0])
        self.assertTrue(out.hc_tree_eligible.all())
        self.assertGreater(out.loc[out.cell_group == 'B', 'delta_auc'].iloc[0], 0)
        # R rule: comparable-sample support is only required with min_consistency.
        selected = select_pyscenic_candidates(out, min_comparable_samples=1)
        self.assertEqual(selected.candidate_exploratory.tolist(), [False, True])
        self.assertEqual(selected.candidate_rank.tolist(), [pd.NA, 1])
        self.assertFalse(selected.candidate_main.any())
        gated = select_pyscenic_candidates(out, min_consistency=0, min_comparable_samples=1)
        self.assertFalse(gated.candidate_exploratory.any())
        self.assertTrue(gated.candidate_rank.isna().all())
        cell = analyze_pyscenic_modules(a, m, sample_column=None)['df']
        self.assertEqual(select_pyscenic_candidates(cell).candidate_exploratory.tolist(), [False, True])
        with self.assertRaisesRegex(ValueError, 'no sample information'):
            select_pyscenic_candidates(cell, min_consistency=0)
        for values, min_cells in [([np.nan, np.nan], 1), ([1., 2.], 2)]:
            with self.subTest(values=values, min_cells=min_cells):
                missing = summarize_pyscenic_auc(
                    a.assign(r=values), m, min_cells_per_sample_group=min_cells)
                self.assertEqual(missing.n_comparable_samples.tolist(), [0, 0])
                self.assertTrue(missing.paired_consistency.isna().all())
                self.assertTrue(missing.comparable_rest_groups_min.isna().all())
                self.assertTrue(missing.comparable_rest_groups_max.isna().all())

    def test_validation_and_nonmutation(self):
        before=copy.deepcopy(self.m)
        analyze_pyscenic_modules(self.a,self.m)['df']
        pd.testing.assert_frame_equal(self.m,before)
        for v in [True,0,1.2]:
            with self.assertRaises(ValueError): summarize_pyscenic_auc(self.a,self.m,min_cells_per_sample_group=v)
        for a in [self.a.astype(str),self.a.fillna(0).astype(bool),self.a.astype(complex)]:
            with self.assertRaises(TypeError): summarize_pyscenic_auc(a,self.m)
        for val in [-1,np.inf]:
            a=self.a.copy(); a.iloc[0,0]=val
            with self.assertRaises(ValueError): summarize_pyscenic_auc(a,self.m)
        with self.assertRaises(ValueError): summarize_pyscenic_auc(self.a,self.m.iloc[:-1])
        m=self.m.copy(); m.iloc[0,1]=None
        with self.assertRaises(ValueError): summarize_pyscenic_auc(self.a,m)
        a=self.a.astype('Float64')
        pd.testing.assert_frame_equal(summarize_pyscenic_auc(a,self.m),summarize_pyscenic_auc(self.a,self.m))
        rev=summarize_pyscenic_auc(self.a.iloc[::-1],self.m)
        pd.testing.assert_frame_equal(rev,summarize_pyscenic_auc(self.a,self.m))

    def test_cell_weighting(self):
        a=pd.concat([self.a.iloc[:1]]*3+[self.a.iloc[1:]])
        a.index=['x1','x2','x3','c2','c3','c4']
        m=pd.concat([self.m.iloc[:1]]*3+[self.m.iloc[1:]]);m.index=a.index
        self.assertEqual(summarize_pyscenic_auc(a,m).iloc[0].mean_auc,1)
        self.assertEqual(summarize_pyscenic_auc(a,m,sample_column=None).iloc[0].mean_auc,.5)
        self.assertFalse(analyze_pyscenic_modules(a,m,sample_column=None)['df'].hc_main_eligible.any())

    def test_hc_boundaries(self):
        for k in [True,0,1.5]:
            with self.assertRaises(ValueError): analyze_pyscenic_modules(self.a,self.m,row_cluster_k=k)
        with self.assertRaises(ValueError): analyze_pyscenic_modules(self.a,self.m,row_cluster_k=2)
        with self.assertRaises(ValueError): analyze_pyscenic_modules(self.a,self.m,row_hclust_method='ward.D2')
        one=analyze_pyscenic_modules(self.a.iloc[:2],self.m.iloc[:2])['df']
        self.assertFalse(one.hc_tree_eligible.any())
        empty=analyze_pyscenic_modules(self.a[['zero','missing']],self.m,row_cluster_k=8)['df']
        self.assertTrue(empty.module.isna().all())

    def test_candidate_and_isolation(self):
        out=analyze_pyscenic_modules(self.a,self.m)['df']
        out['nested']=[[{'v':1}]]*len(out)
        out.attrs['nested']={'x':[1]}
        result=select_pyscenic_candidates(out,min_comparable_samples=1)
        self.assertTrue(result.loc[1,'candidate_exploratory'])
        self.assertFalse(result.candidate_main.any())
        result.loc[0,'nested'][0]['v']=2
        result.attrs['nested']['x'][0]=2
        self.assertEqual(out.loc[0,'nested'][0]['v'],1)
        self.assertEqual(out.attrs['nested']['x'][0],1)
        for kw in [{'min_rss':True},{'min_consistency':1.1},{'min_delta_auc':np.inf},{'min_comparable_samples':False}]:
            with self.assertRaises(ValueError): select_pyscenic_candidates(out,**kw)
        with self.assertRaises(ValueError): select_pyscenic_candidates(pd.concat([out,out]))

    def test_rss_exact_cases(self):
        a=pd.DataFrame({'r':[2.,2.,0.,0.]},index=self.a.index)
        out=analyze_pyscenic_modules(a,self.m)['df']
        self.assertAlmostEqual(out.loc[0,'rss'],1)
        self.assertAlmostEqual(out.loc[1,'rss'],1-np.sqrt(np.log(2)))
        self.assertIsNone(out.loc[1,'rss_reason'])
        a.iloc[:2]=np.nan
        out=analyze_pyscenic_modules(a,self.m)['df']
        self.assertTrue(out.rss.isna().all())

    def test_global_hc_partition_and_permutation(self):
        from scipy.cluster.hierarchy import linkage, cut_tree
        values=np.array([[1.,4.,2.],[2.,3.,8.],[9.,1.,3.],[3.,7.,2.]])
        a=pd.DataFrame(values.T,index=['a','b','c'],columns=['z','a','q','b'])
        m=pd.DataFrame({'celltype':['A','B','C'],'sample_id':['s1']*3},index=a.index)
        out=analyze_pyscenic_modules(a,m,row_cluster_k=2)['df']
        z=(values-values.mean(axis=1,keepdims=True))/values.std(axis=1,ddof=1,keepdims=True)
        expected=cut_tree(linkage(z,method='complete',metric='euclidean'),n_clusters=2).ravel()
        actual=out.groupby('regulon',sort=False).module.first().reindex(a.columns).to_numpy()
        np.testing.assert_array_equal(actual[:,None]==actual,expected[:,None]==expected)
        for column in ['module','row_order']:
            self.assertTrue(out.groupby('regulon')[column].nunique().eq(1).all())
        reversed_out=analyze_pyscenic_modules(a[a.columns[::-1]],m,row_cluster_k=2)['df']
        for column in ['module','row_order']:
            pd.testing.assert_series_equal(out.set_index(['regulon','cell_group'])[column].sort_index(),
                reversed_out.set_index(['regulon','cell_group'])[column].sort_index())
        tied=pd.DataFrame({'z':[1.,4.,2.],'a':[1.,4.,2.],'q':[4.,1.,2.]},index=a.index)
        first=analyze_pyscenic_modules(tied,m,row_cluster_k=2)['df']
        second=analyze_pyscenic_modules(tied[tied.columns[::-1]],m,row_cluster_k=2)['df']
        pd.testing.assert_series_equal(first.set_index(['regulon','cell_group']).row_order.sort_index(),
            second.set_index(['regulon','cell_group']).row_order.sort_index())

    def test_partial_rest_and_candidate_boundaries(self):
        a=pd.DataFrame({'r':[6.,8.,2.,np.nan,4.,10.]},index=list('abcdef'))
        m=pd.DataFrame({'celltype':['A','A','B','B','C','C'],
                        'sample_id':['s1','s2','s1','s2','s1','s2']},index=a.index)
        out=analyze_pyscenic_modules(a,m)['df']
        row=out.iloc[0]
        self.assertEqual(row.mean_auc,7.)
        self.assertEqual(row.rest_mean_auc,4.5)
        self.assertEqual(row.nearest_group_gap,0.)
        self.assertEqual(row.paired_consistency,.5)
        self.assertEqual(row.comparable_rest_groups_min,1)
        self.assertEqual(row.comparable_rest_groups_max,2)
        self.assertTrue(select_pyscenic_candidates(out,group_specificity='highest').iloc[0].candidate_main)
        self.assertFalse(select_pyscenic_candidates(out,group_specificity='unique_highest').iloc[0].candidate_main)
        self.assertFalse(select_pyscenic_candidates(out,min_delta_auc=2.5).iloc[0].candidate_main)
        self.assertTrue(select_pyscenic_candidates(out,min_consistency=.5,min_rss=row.rss).iloc[0].candidate_main)
        a.iloc[:2]=np.nan
        missing=analyze_pyscenic_modules(a,m)['df']
        self.assertEqual(missing.iloc[0].rss_reason,'target_no_observed_cells')
        self.assertFalse(missing.hc_tree_eligible.any())

    def test_finite_large_values_do_not_overflow(self):
        a=pd.DataFrame({'large':[1.0e308,1.0e308,1.0e308,1.0e308]},index=self.a.index)
        out=analyze_pyscenic_modules(a,self.m)['df']
        self.assertTrue(np.isfinite(out.mean_auc).all())
        self.assertTrue(np.isfinite(out.rss).all())
        self.assertTrue(out.mean_auc_z.isna().all())
        self.assertTrue((out.hc_tree_reason=='constant_group_mean').all())

if __name__ == '__main__': unittest.main()
