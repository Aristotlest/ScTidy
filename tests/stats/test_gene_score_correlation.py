import copy
import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from scipy.stats import pearsonr, spearmanr

from sctidy.stats.gene_score_correlation import calculate_gene_score_correlation, correlate_gene_scores
from sctidy.stats.gene_score_correlation_plotting import plot_gene_score_correlation
from sctidy.core.tidy_object import sctidy_object


def scores():
    return pd.DataFrame({'cell_id':[f'c{i}' for i in range(12)],
        'celltype':pd.Categorical(['T']*6+['B']*6, categories=['T','B','unused']),
        'sample':['s1','s1','s2','s2','s3','s3']*2,
        'one':[0.,0.,1.,2.,2.,4., 1.,2.,3.,4.,5.,6.],
        'two':[1.,2.,3.,3.,5.,7., 6.,5.,5.,3.,2.,0.],
        'metadata':[[i] for i in range(12)]})


def adata(storage='dense'):
    rng=np.random.default_rng(42)
    x=rng.integers(0,8,(12,10)).astype(float)
    obs=scores().set_index('cell_id').drop(columns=['one','two'])
    a=ad.AnnData(X=sparse.csr_matrix(x) if storage=='csr' else sparse.csc_matrix(x) if storage=='csc' else x,
                 obs=obs,var=pd.DataFrame(index=[f'g{i}' for i in range(10)]))
    a.layers['counts']=a.X.copy()
    return a


@pytest.mark.parametrize('method',['spearman','pearson'])
def test_cell_and_sample_scipy_oracle_and_metadata(method):
    frame=scores(); before=copy.deepcopy(frame)
    r=correlate_gene_scores(frame,score_names=['one','two'],groupby='celltype',sample_column='sample',correlation_method=method)
    assert r['correlation'].celltype.tolist()==['T','B']
    test=spearmanr if method=='spearman' else pearsonr
    for group in ['T','B']:
        part=frame.loc[frame.celltype==group]
        summary=r['correlation'].set_index('celltype').loc[group]
        expected=test(part.one,part.two)
        np.testing.assert_allclose([summary.correlation,summary.p_value],[expected.statistic,expected.pvalue])
        assert summary.n_cells==6
        np.testing.assert_allclose(summary.r_squared,pearsonr(part.one,part.two).statistic**2)
        samples=part.groupby('sample',sort=False)[['one','two']].mean()
        actual=r['sample_scores'].loc[r['sample_scores'].celltype==group].set_index('sample')
        np.testing.assert_allclose(actual[['one','two']],samples)
        assert actual.n_cells.tolist()==[2,2,2]
        summary=r['sample_correlation'].set_index('celltype').loc[group]
        expected=test(samples.one,samples.two)
        np.testing.assert_allclose([summary.correlation,summary.p_value],[expected.statistic,expected.pvalue])
        assert summary.n_samples==3
    pd.testing.assert_frame_equal(frame,before)
    assert r['cell_scores'].columns.tolist()==frame.columns.tolist()
    assert r['cell_scores'].celltype.dtype==frame.celltype.dtype
    r['cell_scores'].at[0,'metadata'].append('detached')
    assert frame.at[0,'metadata']==[0]


def test_pairwise_missingness_valid_zero_and_separate_metadata_exclusion():
    frame=scores()
    frame.loc[0,'one']=np.nan
    frame.loc[2,'two']=np.inf
    frame.loc[4,'sample']=None
    frame.loc[6,'celltype']=None
    with pytest.warns(UserWarning,match='retained') as warnings:
        r=correlate_gene_scores(frame,score_names=['one','two'],groupby='celltype',sample_column='sample')
    assert len(warnings)==2
    assert len(r['cell_scores'])==12 and r['cell_scores'].loc[1,'one']==0
    assert r['correlation'].n_cells.tolist()==[4,5]
    t=r['sample_scores'].loc[r['sample_scores'].celltype=='T'].set_index('sample')
    assert t.n_cells.tolist()==[1,1,1]
    assert t.loc['s1','one']==0 and t.loc['s1','two']==2
    assert t.loc['s2','one']==2 and t.loc['s2','two']==3


@pytest.mark.parametrize('n,constant,reason',[(2,False,'fewer_than_3_complete_pairs'),(4,True,'constant_score'),(0,False,'fewer_than_3_complete_pairs')])
def test_undefined(n,constant,reason):
    f=scores().iloc[:n].copy()
    if constant: f['one']=0.
    r=correlate_gene_scores(f,score_names=['one','two'])
    row=r['correlation'].iloc[0]
    assert row.reason==reason and row.n_cells==n
    assert pd.isna(row.correlation) and pd.isna(row.p_value) and pd.isna(row.r_squared)


def test_missing_all_groups_empty_summary_and_punctuation_safe():
    frame=scores();frame['celltype']=None
    with pytest.warns(UserWarning):
        r=correlate_gene_scores(frame,score_names=['one','two'],groupby='celltype',sample_column='sample')
    assert r['correlation'].empty and r['sample_scores'].empty and r['sample_correlation'].empty
    assert plot_gene_score_correlation(r) is None
    f=scores();f['group']=['a.b']*6+['a']*6;f['sample']=['c']*6+['b.c']*6
    r=correlate_gene_scores(f,score_names=['one','two'],groupby='group',sample_column='sample')
    assert len(r['sample_scores'])==2


@pytest.mark.parametrize('storage',['dense','csr','csc'])
def test_scoring_matches_single_direct_official_call_and_preserves_input(storage,monkeypatch):
    from tests._ucell_r_reference import r_ucell_scores
    a=adata(storage);before=a.copy()
    # 10 genes, max_rank=10: zero tie blocks rank <= max_rank, so the reference is
    # R UCell's dense-rank semantics (followed by the vendored backend), not upstream.
    ref=r_ucell_scores(a.layers['counts'],list(a.var_names),{'one':['g0','g2'],'two':['g4','g6']},10,
        'average','skip',1.)
    expected=pd.DataFrame(ref,index=a.obs_names)
    from sctidy._vendor import pyucell as backend
    original=backend.compute_ucell_scores;calls=[]
    def counted(*args,**kwargs):
        calls.append(kwargs)
        return original(*args,**kwargs)
    monkeypatch.setattr(backend,'compute_ucell_scores',counted)
    with pytest.warns(UserWarning,match='missing genes excluded'):
        r=calculate_gene_score_correlation(a,['g0','g0','g2','absent'],['g4','g6'],score_names=['one','two'],
            source='layer:counts',groupby='celltype',sample_column='sample')
    assert len(calls)==1
    np.testing.assert_allclose(r['cell_scores'][['one','two']],expected[['one','two']],rtol=1e-14,atol=1e-15)
    assert r['parameters']['effective_max_rank']==10
    assert r['gene_sets']['missing']=={'one':['absent'],'two':[]}
    assert r['gene_sets']['requested']['one']==['g0','g2','absent']
    assert r['cell_scores'].cell_id.tolist()==a.obs_names.tolist()
    pd.testing.assert_frame_equal(a.obs,before.obs)
    np.testing.assert_array_equal(a.X.toarray() if sparse.issparse(a.X) else a.X,
                                  before.X.toarray() if sparse.issparse(before.X) else before.X)
    assert 'one' not in a.obs


def test_raw_feature_axis_overlap_and_facade():
    a=adata();raw=ad.AnnData(X=np.random.default_rng(3).integers(0,8,(12,5)).astype(float),
                           obs=a.obs.copy(),var=pd.DataFrame(index=['r0','r1','r2','r3','r4']))
    a.raw=raw
    obj=sctidy_object(a)
    with pytest.warns(UserWarning,match='overlap'):
        r=obj.calculate_gene_score_correlation(['r0','r1'],['r1','r2'],source='raw',max_rank=4)
    assert r['gene_sets']['overlap']==['r1'] and r['parameters']['effective_max_rank']==4
    assert not hasattr(sctidy_object, 'CalculateGeneScoreCorrelation')
    assert 'score1' not in a.obs


@pytest.mark.parametrize('kwargs',[
    {'score_names':['same','same']}, {'score_names':['cell_id','two']},
    {'groupby':'unknown'}, {'groupby':'one'},
    {'groupby':'sample','sample_column':'sample'}, {'correlation_method':'kendall'},
])
def test_invalid_core_options(kwargs):
    options={'score_names':['one','two']}|kwargs
    with pytest.raises((ValueError,TypeError)):
        correlate_gene_scores(scores(),**options)


def test_invalid_ids_scores_and_metadata():
    f=scores();f.loc[0,'cell_id']=f.loc[1,'cell_id']
    with pytest.raises(ValueError,match='cell_id'):correlate_gene_scores(f,score_names=['one','two'])
    for bad in [True,'x',1+2j]:
        f=scores();f['one']=bad
        with pytest.raises(ValueError,match='numeric'):correlate_gene_scores(f,score_names=['one','two'])
    f=scores();f['bad']=[[1]]*len(f)
    with pytest.raises(ValueError,match='scalar'):correlate_gene_scores(f,score_names=['one','two'],groupby='bad')


@pytest.mark.parametrize('genes',[[],['missing'],['g0+'],['g0-'],'g0',[' g0'],[None]])
def test_invalid_signature(genes):
    with pytest.raises((ValueError,TypeError)):
        calculate_gene_score_correlation(adata(),genes,['g4'])


@pytest.mark.parametrize('kwargs',[{'max_rank':True},{'max_rank':0},{'source':'missing'},{'score_names':['sample','score2']}])
def test_invalid_scoring_options(kwargs):
    with pytest.raises((ValueError,TypeError)):
        calculate_gene_score_correlation(adata(),['g0'],['g4'],**kwargs)


@pytest.mark.parametrize('method',['spearman','pearson'])
@pytest.mark.parametrize('sample_level',[False,True])
def test_real_plot_render_and_statistics_annotation(method,sample_level):
    import matplotlib.pyplot as plt
    r=correlate_gene_scores(scores(),score_names=['one','two'],groupby='celltype',sample_column='sample',correlation_method=method)
    before=r['cell_scores'].copy(deep=True)
    p=plot_gene_score_correlation(r,sample_level=sample_level,plot_n_columns=2)
    fig=p.draw()
    text=[text.get_text() for ax in fig.axes for text in ax.texts]
    assert any(('rho =' if method=='spearman' else 'R² =') in label and 'p' in label for label in text)
    pd.testing.assert_frame_equal(r['cell_scores'],before)
    plt.close(fig)


def test_undefined_plot_no_fit_and_plot_options():
    import matplotlib.pyplot as plt
    f=scores();f['one']=0.
    r=correlate_gene_scores(f,score_names=['one','two'],groupby='celltype')
    p=plot_gene_score_correlation(r)
    assert len(p.layers)==2
    fig=p.draw();plt.close(fig)
    with pytest.raises(ValueError,match='sample_column'):plot_gene_score_correlation(r,sample_level=True)
    for n in [True,0,1.5]:
        with pytest.raises(ValueError):plot_gene_score_correlation(r,plot_n_columns=n)


def test_sample_means_equal_weight_and_no_valid_pairs():
    f=pd.DataFrame({'cell_id':[f'c{i}' for i in range(8)],
                    'sample':['small','medium','medium','large','large','large','invalid','invalid'],
                    'one':[0.,1.,3.,3.,4.,5.,np.nan,2.],
                    'two':[3.,2.,2.,1.,1.,1.,1.,np.inf]})
    r=correlate_gene_scores(f,score_names=['one','two'],sample_column='sample',correlation_method='pearson')
    s=r['sample_scores'].set_index('sample')
    assert s.n_cells.tolist()==[1,2,3,0]
    np.testing.assert_allclose(s.loc[['small','medium','large'],['one','two']],[[0,3],[2,2],[4,1]])
    assert s.loc['invalid',['one','two']].isna().all()
    row=r['sample_correlation'].iloc[0]
    assert row.n_samples==3
    np.testing.assert_allclose([row.correlation,row.r_squared],[-1,1],atol=1e-12)
    assert 0 <= row.p_value < 1e-6


def test_tied_rank_definition_and_nonstandard_names():
    from scipy.stats import rankdata
    f=scores().rename(columns={'one':'Program A','two':'Program/B'})
    r=correlate_gene_scores(f,score_names=['Program A','Program/B'])
    ranks=np.column_stack([rankdata(f['Program A']),rankdata(f['Program/B'])])
    expected=np.corrcoef(ranks,rowvar=False)[0,1]
    np.testing.assert_allclose(r['correlation'].iloc[0].correlation,expected)
    import matplotlib.pyplot as plt
    fig=plot_gene_score_correlation(r).draw();plt.close(fig)


def test_existing_pipeline_compiler_supports_new_entry():
    from sctidy.core.pipeline import exec_pipeline
    ns=exec_pipeline("result = data >>> calculate_gene_score_correlation(['g0'], ['g4'], groupby='celltype')",
                     {'data':adata(),'calculate_gene_score_correlation':calculate_gene_score_correlation})
    assert set(ns['result']['correlation'].celltype)=={'T','B'}


def test_entirely_missing_scores_render_na_not_zero():
    import matplotlib.pyplot as plt
    f=scores();f[['one','two']]=np.nan
    r=correlate_gene_scores(f,score_names=['one','two'],groupby='celltype')
    assert r['correlation'].n_cells.tolist()==[0,0]
    p=plot_gene_score_correlation(r)
    fig=p.draw()
    assert all('NA' in text.get_text() and 'nan' not in text.get_text() for ax in fig.axes for text in ax.texts)
    plt.close(fig)
