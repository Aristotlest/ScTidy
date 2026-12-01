import copy
import numpy as np
import pandas as pd
import pytest
from sctidy.sc_regulon_conditions import analyze_pyscenic_conditions
from sctidy.sc_regulon_specificity import analyze_pyscenic_modules


def fixture():
    ids=[f'c{i}' for i in range(8)]
    a=pd.DataFrame({'TF(+)':[0.,2.,4.,np.nan,3.,5.,8.,10.], 'zero':[0.]*8,
                    'missing':[np.nan]*8},index=ids)
    m=pd.DataFrame({'celltype':pd.Categorical(['A']*8,categories=['A','unused']),
                    'sample_id':np.repeat(['rb','rt','cb','ct'],2),
                    'nested':[[{'x':1}]]*8},index=ids)
    d=pd.DataFrame({'sample_id':['ct','rb','cb','rt'],'genotype':['cmp','ref','cmp','ref'],
                    'treatment':['on','off','off','on']})
    return a,m,d


def call(a=None,m=None,d=None,**kwargs):
    aa,mm,dd=fixture()
    return analyze_pyscenic_conditions(aa if a is None else a,mm if m is None else m,
        sample_design=dd if d is None else d,genotype_levels=['ref','cmp'],
        treatment_levels=['off','on'],**kwargs)


def test_hand_oracle_na_zero_and_no_inference():
    r=call();q=r['response_df'].set_index('regulon')
    np.testing.assert_allclose(q.loc['TF(+)',['cond_reference_baseline_auc','cond_reference_target_auc',
        'cond_comparison_baseline_auc','cond_comparison_target_auc']].astype(float),[1,4,4,9])
    np.testing.assert_allclose(q.loc['TF(+)',['cond_reference_treatment_delta',
        'cond_comparison_treatment_delta','cond_response_difference']].astype(float),[3,5,2])
    assert q.loc['zero','cond_response_difference']==0
    assert pd.isna(q.loc['missing','cond_response_difference'])
    assert not q.loc['missing','cond_response_comparable']
    assert not any('p_value' in c or 'fold_change' in c for c in q)
    s=r['sample_df'].query("regulon=='TF(+)' and sample_id=='rt'").iloc[0]
    assert s.cond_n_cells==2 and s.cond_n_valid==1 and s.cond_valid_fraction==.5
    assert set(r['sample_df'].cell_group)=={'A'}
    assert not len(r['module_summary'])


def test_threshold_and_absent_sample_are_na_never_zero():
    a,m,d=fixture()
    r=call(a.iloc[:-2],m.iloc[:-2],d,min_cells_per_sample_group=2)
    assert r['diagnostics']['missing_design_samples']==['ct']
    s=r['sample_df'].query("sample_id=='ct'")
    assert s.cond_n_cells.eq(0).all() and s.cond_mean_auc.isna().all()
    q=r['response_df'].set_index('regulon')
    assert pd.isna(q.loc['TF(+)','cond_reference_treatment_delta'])
    assert not q.cond_response_comparable.any()
    assert q.loc['zero','cond_reference_treatment_delta']==0


def test_explicit_direction_and_alignment():
    a,m,d=fixture()
    expected=call()['response_df']
    pd.testing.assert_frame_equal(call(a.iloc[::-1],m,d.iloc[::-1])['response_df'],expected)
    reverse=analyze_pyscenic_conditions(a,m,sample_design=d,genotype_levels=['cmp','ref'],treatment_levels=['off','on'])
    np.testing.assert_allclose(reverse['response_df'].cond_response_difference,-expected.cond_response_difference,equal_nan=True)
    reverse=analyze_pyscenic_conditions(a,m,sample_design=d,genotype_levels=['ref','cmp'],treatment_levels=['on','off'])
    np.testing.assert_allclose(reverse['response_df'].cond_response_difference,-expected.cond_response_difference,equal_nan=True)
    with pytest.raises(ValueError,match='barcode'):call(a.iloc[:-1],m,d)


def test_complete_module_denominator_not_comparable_subset():
    a,m,d=fixture()
    module=pd.DataFrame({'regulon':['TF(+)','zero','missing','not_in_auc'],
                         'hc_module':pd.array([1,1,1,1],dtype='Int64'),
                         'hc_tree_eligible':[True]*4})
    long=pd.concat([module.assign(cell_group='A'),module.assign(cell_group='B')],ignore_index=True)
    r=call(module_table=long)
    s=r['module_summary'].query("cond_contrast=='response_difference'").iloc[0]
    assert s.cond_n_module_regulons==4 and s.cond_n_comparable==2
    assert s.cond_fraction_comparable==.5 and s.cond_mean_delta==1
    assert s.cond_n_positive==1 and s.cond_n_zero==1
    bad=long.copy();bad.loc[4,'hc_module']=2
    with pytest.raises(ValueError,match='consistent'):call(module_table=bad)
    # Native all-ineligible long HC output is accepted without shrinking AUC rows.
    native=analyze_pyscenic_modules(a,m)
    out=call(module_table=native)
    assert len(out['response_df'])==3 and out['module_summary'].empty


@pytest.mark.parametrize('case',['replicate','unknown','duplicate_sample','extra_column','one_level','null','negative','inf','same_column','no_sample'])
def test_invalid_contract(case):
    a,m,d=fixture();kw={}
    if case=='replicate':d.loc[0,['genotype','treatment']]=['ref','off']
    if case=='unknown':m.iloc[0,m.columns.get_loc('sample_id')]='other'
    if case=='duplicate_sample':d.loc[0,'sample_id']='rb'
    if case=='extra_column':d['other']=1
    if case=='one_level':d['genotype']='ref'
    if case=='null':m.loc['c0','sample_id']=None
    if case=='negative':a.iloc[0,0]=-1.
    if case=='inf':a.iloc[0,0]=np.inf
    if case=='same_column':kw['sample_column']='celltype'
    if case=='no_sample':kw['sample_column']=None
    with pytest.raises((ValueError,TypeError)):call(a,m,d,**kw)


def test_nonmutation_and_typed_outputs():
    a,m,d=fixture();aa=a.copy(deep=True);mm=copy.deepcopy(m);dd=d.copy(deep=True)
    r=call(a,m,d)
    pd.testing.assert_frame_equal(a,aa);pd.testing.assert_frame_equal(m,mm);pd.testing.assert_frame_equal(d,dd)
    assert r['response_df'].cell_group.dtype==m.celltype.dtype
    assert str(r['response_df'].hc_module.dtype)=='Int64'
    r['settings']['sample_design'].iloc[0,0]='changed'
    pd.testing.assert_frame_equal(d,dd)


def test_tuple_design_labels_do_not_delimiter_collide():
    a,m,d=fixture()
    d['genotype']=d.genotype.map({'ref':'a__b','cmp':'a'})
    d['treatment']=d.treatment.map({'off':'c','on':'b__c'})
    out=analyze_pyscenic_conditions(a,m,sample_design=d,genotype_levels=['a__b','a'],treatment_levels=['c','b__c'])
    assert out['response_df'].iloc[0].cond_response_difference==2


def test_pipeline_compiler_call():
    from sctidy.pipeline import exec_pipeline
    a,m,d=fixture()
    ns=exec_pipeline("r = auc >>> analyze_pyscenic_conditions(metadata, sample_design=design, genotype_levels=['ref','cmp'], treatment_levels=['off','on'])",
        {'auc':a,'metadata':m,'design':d,'analyze_pyscenic_conditions':analyze_pyscenic_conditions})
    assert ns['r']['response_df'].iloc[0].cond_response_difference==2
