"""Synthetic production acceptance; no R, conorm or external pylimma."""
import subprocess
import sys
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from numpy.testing import assert_allclose
from sctidy.stats.bulk_limma import run_bulk_limma
from sctidy._vendor.tmm import tmm_normalization, filter_by_cpm


class BulkLimmaTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(47421)
        base = rng.uniform(30, 400, 160)
        mu = base[:, None] * np.array([.8, 1, 1.2, .9, 1.3, 1.1])[None, :]
        mu[:20, 3:] *= 4
        mu[20:40, 3:] *= .25
        values = rng.negative_binomial(35, 35/(35+mu))
        values[-3:] = 0
        self.c = pd.DataFrame(values, index=[f'g{i}' for i in range(160)], columns=[f's{i}' for i in range(6)])
        self.m = pd.DataFrame({'group': ['A']*3+['B']*3, 'unit': [f'u{i}' for i in range(6)]}, index=self.c.columns)
        self.args = dict(condition='group', biological_unit='unit', reference='A', contrast='B', min_cpm=1, min_samples=2, tmm_reference_sample='s0')

    def run_model(self, c=None, m=None, **kwargs):
        # Two-group comparison through the merged multi-contrast API ('contrast - reference').
        args = dict(self.args, **kwargs)
        name = f"{args.pop('contrast')} - {args.pop('reference')}"
        args.setdefault('filter_method', 'cpm')
        return run_bulk_limma(self.c if c is None else c, self.m if m is None else m, [name], **args)

    def test_full_chain(self):
        c, m = self.c.copy(deep=True), self.m.copy(deep=True)
        o = self.run_model()
        t = o['df']['B - A']; keep = t.passed_filter.to_numpy()
        x = o['design'].to_numpy(); w = o['voom']['weights']; e = o['voom']['E']
        b = np.array([np.linalg.lstsq(x*np.sqrt(ww[:, None]), y*np.sqrt(ww), rcond=None)[0] for y, ww in zip(e,w)])
        assert_allclose(b,o['weighted_fit']['coefficients'],rtol=2e-12,atol=2e-12)
        assert_allclose(e,np.log2((self.c.to_numpy()[keep]+.5)/(o['libraries'].effective_library_size.to_numpy()[None,:]+1)*1e6),rtol=0,atol=0)
        assert_allclose(o['fit']['df_residual'],4)
        self.assertTrue(np.all(np.isfinite(w) & (w > 0)))
        self.assertGreater(t.loc[:19,'log_fc'].median(),1)
        self.assertLess(t.loc[20:39,'log_fc'].median(),-1)
        self.assertTrue(t.loc[~keep,['log_fc','p_value','fdr']].isna().all().all())
        p=t.loc[keep,'p_value'].to_numpy(); order=np.argsort(p)
        q=np.minimum.accumulate((p[order]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1].clip(0,1)
        assert_allclose(t.loc[keep,'fdr'].to_numpy()[order],q,rtol=1e-14)
        assert_allclose(np.exp(np.log(o['libraries'].norm_factor).mean()),1,atol=2e-16)
        assert_allclose(o['libraries'].effective_library_size,o['libraries'].library_size*o['libraries'].norm_factor)
        rev=self.run_model(reference='B',contrast='A')['df']['A - B']
        assert_allclose(t.log_fc,-rev.log_fc,equal_nan=True,atol=1e-12)
        assert_allclose(t['p_value'],rev['p_value'],equal_nan=True,atol=1e-12)
        perm=self.run_model(self.c.iloc[:,::-1],self.m.iloc[::-1])['df']['B - A']
        assert_allclose(t.log_fc,perm.log_fc,equal_nan=True,atol=1e-10)
        pd.testing.assert_frame_equal(self.c,c); pd.testing.assert_frame_equal(self.m,m)

    def test_invalid_counts_and_axes(self):
        for value in [-1,.5,np.nan,np.inf,float(2**53)]:
            with self.subTest(value=value):
                c=self.c.astype(float); c.iloc[0,0]=value
                with self.assertRaises(ValueError): self.run_model(c)
        for dtype in [bool,complex]:
            with self.assertRaises(ValueError): self.run_model(self.c.astype(dtype))
        for axis in ['index','columns']:
            c=self.c.copy(); setattr(c,axis,['duplicate']*len(getattr(c,axis)))
            with self.assertRaises(ValueError): self.run_model(c)
        c=self.c.copy(); c.iloc[:,0]=0
        with self.assertRaises(ValueError): self.run_model(c)
        c.iloc[-1,0]=1
        with self.assertRaises(ValueError): self.run_model(c)
        c=self.c.astype(float); c.iloc[:2,:]=2**52
        with self.assertRaises(ValueError): self.run_model(c)

    def test_metadata_and_filter_rejections(self):
        with self.assertRaises(ValueError): self.run_model(m=self.m.iloc[:-1])
        m=self.m.copy(); m.iloc[0,1]=m.iloc[1,1]
        with self.assertRaises(ValueError): self.run_model(m=m)
        m=self.m.copy(); m['group']=['A']+['B']*5
        with self.assertRaises(ValueError): self.run_model(m=m)
        m=self.m.copy(); m.iloc[0,0]=None
        with self.assertRaises(ValueError): self.run_model(m=m)
        for value in [True,0,7,1.5]:
            with self.assertRaises(ValueError): self.run_model(min_samples=value)
        for kwargs in [dict(min_cpm=1e9),dict(min_cpm=True),dict(trim_lfc=.5),dict(trim_sum=-1),dict(tmm_reference_sample='absent')]:
            with self.assertRaises(ValueError): self.run_model(**kwargs)
        c=self.c.copy(); c.iloc[:,:]=0
        for j in range(6): c.iloc[j*2:j*2+2,j]=100
        with self.assertRaisesRegex(ValueError,'no common positive'): self.run_model(c,min_samples=1)

    def test_r_tpm_contract_is_not_aliased_and_more_groups_allowed(self):
        for keyword, value in [('expression_data', self.c), ('sample_metadata', self.m),
                               ('input_type', 'TPM'), ('reference', 'A')]:
            with self.subTest(keyword=keyword):
                with self.assertRaisesRegex(TypeError, keyword):
                    run_bulk_limma(self.c, self.m, ['B - A'], condition='group',
                                   biological_unit='unit', **{keyword: value})
        extra = pd.concat([self.m, pd.DataFrame({'group': ['A'], 'unit': ['extra']}, index=['extra'])])
        with self.assertRaisesRegex(ValueError, 'exactly matching'):
            self.run_model(m=extra)
        three = self.m.copy()
        three['group'] = ['A', 'A', 'B', 'B', 'C', 'C']
        out = run_bulk_limma(self.c, three, ['B - A', 'C - A'], condition='group',
                             biological_unit='unit', min_cpm=1, min_samples=2, filter_method='cpm')
        self.assertEqual(list(out['df']), ['B - A', 'C - A'])
        with self.assertRaisesRegex(ValueError, 'comparisons are required'):
            run_bulk_limma(self.c, self.m, condition='group', biological_unit='unit')

    def test_backend_na_family(self):
        from sctidy.stats import bulk_limma
        real=bulk_limma.e_bayes
        def inject(*args,**kwargs):
            f=real(*args,**kwargs); f['p_value'][0,0]=np.nan; return f
        with patch('sctidy.stats.bulk_limma.e_bayes',side_effect=inject):
            t=self.run_model()['df']['B - A']
        p=t.loc[t.passed_filter,'p_value'].to_numpy(); filled=np.where(np.isnan(p),1,p); ix=np.argsort(filled)
        q=np.minimum.accumulate((filled[ix]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1].clip(0,1)
        actual=t.loc[t.passed_filter,'fdr'].to_numpy()[ix]; good=~np.isnan(p[ix])
        assert_allclose(actual[good],q[good],rtol=1e-14)
        self.assertTrue(np.isnan(actual[~good]).all())

    def test_hand_arithmetic_and_explicit_filter(self):
        c=pd.DataFrame({'r':[20,20], 's':[10,30]},index=['a','b'])
        v1=1/10-1/40+1/20-1/40; v2=1/30-1/40+1/20-1/40
        estimate=((-1)/v1+np.log2(1.5)/v2)/(1/v1+1/v2)
        o=tmm_normalization(c,reference_sample='r',trim_lfc=0,trim_sum=0)
        assert_allclose(o['norm_factors'],[2**(-estimate/2),2**(estimate/2)],rtol=2e-15)
        keep=filter_by_cpm(self.c,min_cpm=1,min_samples=2)
        pd.testing.assert_series_equal(keep,pd.Series((self.c/self.c.sum()*1e6>=1).sum(axis=1)>=2,name='passed_filter'))

    def test_fresh_process_no_external_backends(self):
        script='''
import sys, importlib.abc
class Block(importlib.abc.MetaPathFinder):
 def find_spec(self, fullname, path=None, target=None):
  if fullname.split('.')[0] in {'conorm','pylimma','edgeR','rpy2'}:
   raise ImportError('blocked external backend')
sys.meta_path.insert(0,Block())
from tests.test_bulk_limma import BulkLimmaTests
case=BulkLimmaTests(); case.setUp(); case.test_full_chain()
'''
        # tests need not be a package; load the test file explicitly instead.
        script=script.replace('from tests.test_bulk_limma import BulkLimmaTests',"import runpy\nBulkLimmaTests=runpy.run_path('tests/test_bulk_limma.py')['BulkLimmaTests']")
        result=subprocess.run([sys.executable,'-B','-c',script],capture_output=True,text=True,timeout=120)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)


if __name__ == '__main__':
    unittest.main()
