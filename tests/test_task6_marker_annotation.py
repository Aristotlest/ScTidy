"""Finite Python-only synthetic marker-to-manual-annotation oracles."""
import unittest
import numpy as np
import pandas as pd
import anndata as ad
from scipy import sparse
from plotnine import ggplot, theme, labs
from sctidy.annotation.markers import find_all_markers, summarize_marker_consistency
from sctidy.plotting.dotplot import prepare_dotplot, plot_dotplot
from sctidy.annotation.manual_labels import annotate_cells_manual
from sctidy.stats.sample_analysis import summarize_composition
from sctidy.plotting.visualization import summarize_expression


def fixture(dense=False):
    x = np.tile([[3., 0., 2., 0.], [0., 3., 2., 0.]], (12, 1))
    a = ad.AnnData(x if dense else sparse.csr_matrix(x),
        obs=pd.DataFrame({'cluster':['A','B']*12, 'sample':['s1']*12+['s2']*12},
                         index=[f'c{i}' for i in range(24)]),
        var=pd.DataFrame({'symbol':['T','B','MT-X','T']}, index=['idT','idB','idMT','idDup']))
    a.layers['lognorm'] = a.X.copy()
    a.uns['payload'] = {'nested':['original']}
    a.obs['payload'] = [{'x':[]} for _ in range(24)]
    return a


class Task6Tests(unittest.TestCase):
    def test_dense_sparse_hand_oracle_and_canvas(self):
        for dense in (True, False):
            a=fixture(dense)
            a.obs['cluster']=pd.Categorical(a.obs.cluster, categories=['B','A','unused'])
            t=summarize_expression(a, source='layer:lognorm', features=['idT','idB'], groupby='cluster')
            q=t.set_index(['group','feature'])
            self.assertEqual(q.loc[('A','idT'),'mean'],3)
            self.assertEqual(q.loc[('A','idT'),'pct_expressing'],100)
            self.assertEqual(q.loc[('B','idT'),'pct_expressing'],0)
            self.assertTrue(np.isnan(q.loc[('unused','idT'),'mean']))
            for scale in (False, True):
                p=plot_dotplot(prepare_dotplot(a, source='layer:lognorm', features=['idB','idT'],
                                                             cell_type_column='cluster', scale=scale))
                self.assertIsInstance(p,ggplot)
                (p+theme(figure_size=(5,3))+labs(title='oracle')).draw().canvas.draw()
            self.assertNotIn('color_mean',a.obs)

    def test_missing_expression_denominator(self):
        a=fixture(True); a.X[0,0]=np.nan
        t=summarize_expression(a,source='X',features=['idT'],groupby='cluster')
        self.assertEqual(t.iloc[0].n_valid,11)
        self.assertEqual(t.iloc[0].n_missing,1)
        self.assertEqual(t.iloc[0].pct_expressing,100)

    def test_consistency_eligible_na_neutral(self):
        a=fixture(); a.obs.loc[a.obs['sample']=='s2','cluster']='A'
        pairs=pd.DataFrame({'cluster':['A','A'], 'gene_id':['idT','idMT']})
        out=summarize_marker_consistency(a,source='X',groupby='cluster',sample_column='sample',markers=pairs)
        self.assertEqual(list(out),['detail','summary'])
        detail,summary=out['detail'],out['summary']
        self.assertTrue(detail.loc[detail['sample_id']=='s2','pct_difference'].isna().all())
        self.assertEqual(summary.eligible_samples.tolist(),[1,1])
        self.assertEqual(summary.direction_consistency.tolist(),[1,0])
        self.assertEqual(summary.neutral_samples.tolist(),[0,1])
        none=summarize_marker_consistency(a,source='X',groupby='cluster',sample_column='sample',markers=pairs,min_cells=20)['summary']
        self.assertTrue(none.direction_consistency.isna().all())
        self.assertEqual(none.eligible_samples.tolist(),[0,0])

    def test_real_markers_symbol_ids_source_seed(self):
        a=fixture(); a.layers['reversed']=a.X[:,[1,0,2,3]].copy()
        opts=dict(groupby='cluster',route='scanpy',sample_column='sample',gene_symbol_column='symbol',exclude_ensembl=False)
        t=find_all_markers(a,source='X',**opts)
        self.assertEqual(set(t.gene_id),{'idT','idB'})
        self.assertEqual(t.attrs['random_state'],42)
        self.assertEqual(t.attrs['route'],'scanpy')
        self.assertTrue((t.n_samples_group==2).all())
        self.assertEqual(t.loc[t.cluster=='A','gene_id'].tolist(),['idT'])
        reverse=find_all_markers(a,source='layer:reversed',**opts)
        self.assertEqual(reverse.loc[reverse.cluster=='A','gene_id'].tolist(),['idB'])
        for seed in (42,7):
            one=find_all_markers(a,source='X',max_cells_per_ident=6,random_seed=seed,**opts)
            two=find_all_markers(a,source='X',max_cells_per_ident=6,random_seed=seed,**opts)
            pd.testing.assert_frame_equal(one,two)
            self.assertEqual(one.attrs['random_state'],seed)
            self.assertTrue((one.n_cells_group==6).all())
        self.assertEqual(a.var.loc['idDup','symbol'],'T')
        with self.assertRaises(ValueError): find_all_markers(a[:2].copy(),source='X',groupby='cluster',route='scanpy')
        with self.assertRaises(ValueError): find_all_markers(a,source='X',groupby='cluster',route='scanpy',groups=[])
        with self.assertRaises(ValueError): find_all_markers(a,source='X',groupby='cluster',route='scanpy',final_min_log2_fc=100)

    def test_annotation_copy_na_identity_atomicity(self):
        a=fixture(); a.obs.loc['c0','cluster']=None
        b=annotate_cells_manual(a,groupby='cluster',mapping={'A':'Alpha'},column='celltype',unmapped='na')
        self.assertTrue(pd.isna(b.obs.loc['c0','celltype']))
        self.assertTrue(b.obs.loc[b.obs.cluster=='B','celltype'].isna().all())
        b.obs.at['c1','payload']['x'].append(1)
        b.uns['payload']['nested'].append('copy')
        self.assertEqual(a.obs.at['c1','payload']['x'],[])
        self.assertEqual(a.uns['payload']['nested'],['original'])
        self.assertNotIn('celltype',a.obs)
        for args in ({'mapping':{'unknown':'X'}}, {'mapping':{'A':'X'},'column':'cluster'}, {'mapping':{'A':'X'},'unmapped':'error'}):
            kw=dict(groupby='cluster',mapping={'A':'X'},column='celltype',inplace=True);kw.update(args)
            with self.assertRaises(ValueError): annotate_cells_manual(a,**kw)
            self.assertNotIn('celltype',a.obs)
        a.uns['sctidy']={'defaults':{'idents':'active'},'manual_annotation':{'stale':{}}}
        a.obs['active']=pd.Categorical(['old']*24)
        for col in ('active','stale'):
            with self.assertRaises(ValueError): annotate_cells_manual(a,groupby='cluster',mapping={'A':'X'},column=col,overwrite=False,inplace=True)
        self.assertEqual(set(a.obs.active),{'old'})
        self.assertIs(annotate_cells_manual(a,groupby='cluster',mapping={'A':'X'},column='ct',inplace=True),a)

    def test_composition_empty_and_absent(self):
        a=fixture(); a.obs.loc[a.obs['sample']=='s2','cluster']='A'
        table=summarize_composition(a,sample_column='sample',groupby='cluster',samples=pd.DataFrame({'sample_id':['s1','s2','empty']}))
        self.assertEqual(table.loc[(table.sample_id=='s2') & (table.group=='B'),'proportion'].iloc[0],0)
        self.assertTrue(table.loc[table.sample_id=='empty','proportion'].isna().all())
        for features in ([],['unknown']):
            with self.assertRaises(ValueError): prepare_dotplot(a,source='X',features=features,cell_type_column='cluster')

class BackendAndSymbolTests(unittest.TestCase):
    def test_real_backend_seed_and_qc_duplicate_symbols(self):
        from unittest.mock import patch
        import scanpy as sc
        a=fixture()
        a.var['symbol']=['MT-TEST','B','T','T']
        with patch.object(sc.tl, 'rank_genes_groups', wraps=sc.tl.rank_genes_groups) as real:
            t=find_all_markers(a,source='X',groupby='cluster',route='scanpy',gene_symbol_column='symbol',random_seed=17)
        self.assertEqual(real.call_args.kwargs['random_state'],17)
        self.assertNotIn('idT',set(t.gene_id))
        self.assertIn('idB',set(t.gene_id))
        a=fixture()
        a.X[0,3]=3
        t=summarize_expression(a,source='X',features=['idT','idDup'],groupby='cluster')
        self.assertEqual(t.loc[(t.group=='A') & (t.feature=='idDup'),'mean'].iloc[0],0.25)
        self.assertEqual(t.loc[(t.group=='A') & (t.feature=='idT'),'mean'].iloc[0],3)
        markers=find_all_markers(a,source='X',groupby='cluster',route='scanpy',exclude_qc_genes=False)
        row=markers.loc[(markers.cluster=='A') & (markers.gene_id=='idT')].iloc[0]
        expected=np.log2((np.expm1(3.)+1e-9)/(np.expm1(0.)+1e-9))
        self.assertAlmostEqual(row.avg_log2_fc,expected,places=4)


class HistoricalAnnotationIsolationTests(unittest.TestCase):
    def test_consecutive_copy_and_overwrite_detach_historical_evidence(self):
        import pickle
        from sctidy.core.tidy_object import sctidy_object
        for wrapped in (False, True):
            for overwrite in (False, True):
                with self.subTest(wrapped=wrapped, overwrite=overwrite):
                    a = fixture()
                    first = annotate_cells_manual(a, groupby='cluster', mapping={'A':'T','B':'B'}, column='old')
                    records = first.uns['sctidy']['manual_annotation']
                    records['old']['nested'] = {'items':[{'values':[1]}]}
                    records['old']['objects'] = pd.DataFrame({'payload':[{'values':[1]}]})
                    records['old']['series'] = pd.Series([{'values':[1]}], dtype=object)
                    first.uns['ordinary'] = {'frame':pd.DataFrame({'payload':[[{'values':[1]}]]}),
                                             'series':pd.Series([{'values':[1]}], dtype=object)}
                    # A second historical record survives even when 'old' is overwritten.
                    records['history'] = {'frame':pd.DataFrame({'payload':[{'values':[1]}]})}
                    before = pickle.dumps(first)
                    source = sctidy_object(first, validate=False) if wrapped else first
                    output = annotate_cells_manual(source, groupby='cluster', mapping={'A':'New','B':'B'},
                                                   column='old' if overwrite else 'new', overwrite=overwrite)
                    result = output.adata if wrapped else output
                    old = result.uns['sctidy']['manual_annotation']['old']
                    old['mapping_table'].loc[0,'n_cells'] = 999
                    if not overwrite:
                        old['nested']['items'][0]['values'].append(2)
                        old['objects'].iat[0,0]['values'].append(2)
                        old['series'].iat[0]['values'].append(2)
                    result.uns['sctidy']['manual_annotation']['history']['frame'].iat[0,0]['values'].append(2)
                    result.uns['ordinary']['frame'].iat[0,0][0]['values'].append(2)
                    result.uns['ordinary']['series'].iat[0]['values'].append(2)
                    self.assertEqual(pickle.dumps(first), before)
                    self.assertEqual(first.uns['sctidy']['manual_annotation']['old']['mapping_table'].loc[0,'n_cells'], 12)
