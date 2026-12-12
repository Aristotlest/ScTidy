import unittest
import numpy as np
import pandas as pd
from sctidy.regulon import regulon_io as sc_regulon_io
from sctidy.regulon.regulon_io import binarize_pyscenic_activity

class RegulonIOTests(unittest.TestCase):
    def test_strict_thresholds_na_and_signed_names(self):
        auc = pd.DataFrame({'TF(+)':[0, 1, np.nan], 'TF(-)':[2, 3, 4]}, index=['c1','c2','c3'])
        out = binarize_pyscenic_activity(auc, pd.Series({'TF(-)':3, 'TF(+)':0}))
        self.assertEqual(out['TF(+)'].tolist(), [0, 1, pd.NA])
        self.assertEqual(out['TF(-)'].tolist(), [0, 0, 1])
        with self.assertRaises(ValueError): binarize_pyscenic_activity(auc, pd.Series({'TF(+)':0}))

    def test_loom_reader_removed(self):
        # scTidy dropped loom/HDF5 AUC input; pass a cells x regulons DataFrame instead.
        self.assertFalse(hasattr(sc_regulon_io, 'read_pyscenic_regulon_activity'))

    def test_binary_validation(self):
        a=pd.DataFrame({'r':[0.,1.,np.nan]},index=['NA','b','c'])
        t=pd.Series([np.nan],index=['r'])
        with self.assertRaises(ValueError):binarize_pyscenic_activity(a,t)
        self.assertTrue(binarize_pyscenic_activity(a,t,missing_threshold='na').isna().all().all())
        for t in [pd.Series(['0'],index=['r']),pd.Series([True],index=['r']),pd.Series([complex(1)],index=['r'])]:
            with self.assertRaises(TypeError):binarize_pyscenic_activity(a,t)
        for t in [pd.Series([np.inf],index=['r']),pd.Series([0,0],index=['r','r']),pd.Series([0],index=['unknown'])]:
            with self.assertRaises(ValueError):binarize_pyscenic_activity(a,t)

if __name__ == '__main__': unittest.main()
