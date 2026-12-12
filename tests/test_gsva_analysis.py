import importlib.util
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from sctidy.stats.gsva_analysis import run_gsva


class GsvaAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.expression = pd.DataFrame(
            [[1, 2, 3], [3, 2, 1], [2, 4, 1], [5, 3, 2], [1, 1, 2], [4, 2, 5]],
            index=["001", "A", "b", "c", "d", "e"], columns=["s1", "s2", "s3"],
        )
        self.sets = {"exact": ["001", "A", "b"], "lower": ["c", "d", "e"]}

    @unittest.skipUnless(importlib.util.find_spec('gseapy'), 'optional gseapy backend not installed')
    def test_gaussian_poisson_real_backend_and_exact_ids(self):
        from importlib import import_module
        GSVA = import_module("gseapy.gsva").GSVA
        for kcdf, frame in (("Gaussian", self.expression.astype(float)), ("Poisson", self.expression)):
            result = run_gsva(frame, gene_sets=self.sets, kcdf=kcdf, min_gene_set_size=2, max_gene_set_size=4, random_seed=17)
            class Exact(GSVA):
                def check_uppercase(self, gene_list):
                    return True
            # run_gsva feeds rows in reverse so GSEApy tie-breaking equals R
            # colRanks(ties.method = "last"); the direct reference does the same.
            direct = Exact(data=frame.astype(float).iloc[::-1], gene_sets=self.sets, outdir=None, kcdf=kcdf,
                           min_size=2, max_size=4, random_seed=17, threads=1, verbose=False)
            direct.run()
            pd.testing.assert_frame_equal(result, direct.res2d.copy())
            self.assertEqual(set(result.Term), set(self.sets))

    @unittest.skipUnless(importlib.util.find_spec('gseapy'), 'optional gseapy backend not installed')
    def test_object_conversion_case_identity_and_input_unchanged(self):
        original = self.expression.copy(deep=True)
        obj = self.expression.astype(object)
        pd.testing.assert_frame_equal(
            run_gsva(obj, gene_sets=self.sets, min_gene_set_size=2, max_gene_set_size=4),
            run_gsva(self.expression.astype(float), gene_sets=self.sets, min_gene_set_size=2, max_gene_set_size=4),
        )
        pd.testing.assert_frame_equal(self.expression, original)
        self.assertIn("001", self.expression.index)

    def test_validation_and_no_eligible_terms(self):
        invalid = [
            self.expression.assign(s1=[1, 2, np.nan, 4, 5, 6]),
            self.expression.assign(s1=[1, 2, np.inf, 4, 5, 6]),
            self.expression.assign(s1=[1, 2, 1 + 2j, 4, 5, 6]),
            self.expression.assign(s1=[True, 2, 3, 4, 5, 6]),
            self.expression.set_axis(["001", "A", "b", "c", "d", "A"], axis=0),
        ]
        for frame in invalid:
            with self.subTest(frame=frame), self.assertRaises((TypeError, ValueError)):
                run_gsva(frame, gene_sets=self.sets, min_gene_set_size=2, max_gene_set_size=4)
        with self.assertRaises(ValueError):
            run_gsva(self.expression, gene_sets=self.sets, kcdf="none", min_gene_set_size=2)
        with self.assertRaises(ValueError):
            run_gsva(self.expression, gene_sets={"full": list(self.expression.index)}, min_gene_set_size=2)
        with self.assertRaises(ValueError):
            run_gsva(self.expression, gene_sets={"outside": ["x", "y"]}, min_gene_set_size=2)
        with self.assertRaisesRegex(ValueError, "Poisson kcdf requires nonnegative integer counts"):
            run_gsva(self.expression.assign(s1=[-1, 2, 3, 4, 5, 6]), gene_sets=self.sets, kcdf="Poisson",
                     min_gene_set_size=2)
        # Gaussian accepts negative values (as R GSVA) and numpy / infinite size bounds.
        shifted = self.expression.astype(float) - 3
        pd.testing.assert_frame_equal(
            run_gsva(shifted, gene_sets=self.sets, min_gene_set_size=np.int64(2), max_gene_set_size=float("inf")),
            run_gsva(shifted, gene_sets=self.sets, min_gene_set_size=2, max_gene_set_size=4))
        with self.assertRaises(ValueError):
            run_gsva(self.expression.astype(float) / 2, gene_sets=self.sets, kcdf="Poisson", min_gene_set_size=2)

    @unittest.skipUnless(importlib.util.find_spec('gseapy'), 'optional gseapy backend not installed')
    def test_numeric_guardrails_and_rank_power_boundary(self):
        import os
        import subprocess
        import sys

        for weight in (1, 100):
            result = run_gsva(self.expression.astype(float), gene_sets=self.sets,
                              min_gene_set_size=2, max_gene_set_size=4, weight=weight)
            self.assertTrue(np.isfinite(result.ES).all())
        for weight in (1000, 1e308):
            with self.subTest(weight=weight), self.assertRaisesRegex(ValueError, "weight"):
                with patch("gseapy.gsva.GSVA") as backend:
                    run_gsva(self.expression.astype(float), gene_sets=self.sets,
                             min_gene_set_size=2, max_gene_set_size=4, weight=weight)
                    backend.assert_not_called()

        # Keep backend failures and extreme floating-point probes out of pytest's process.
        code = """
import pandas as pd
from sctidy.stats.gsva_analysis import run_gsva
x = pd.DataFrame([[1,2,3],[3,2,1],[2,4,1],[5,3,2],[1,1,2],[4,2,5]],
                  index=['001','A','b','c','d','e'], columns=['s1','s2','s3'])
for scale in (1e-308, 1e160):
    try:
        run_gsva(x * scale, gene_sets={'t':['001','A','b']}, min_gene_set_size=2, max_gene_set_size=4)
    except ValueError as exc:
        assert 'variance/bandwidth' in str(exc)
    else:
        raise AssertionError(f'accepted unsafe Gaussian scale {scale}')
constant = pd.DataFrame([[0.,0.,0.],[1.,2.,3.],[3.,2.,1.],[2.,4.,1.]],
                        index=['zero','a','b','c'], columns=['x','y','z'])
import warnings
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter('always')
    r = run_gsva(constant, gene_sets={'t':['zero','a']}, min_gene_set_size=1, max_gene_set_size=2)
assert len(r) == 3  # 'zero' is discarded as in R GSVA; t keeps one gene
assert any('1 row(s) with constant values' in str(w.message) for w in caught)
try:
    run_gsva(constant, gene_sets={'t':['zero','a']}, min_gene_set_size=2, max_gene_set_size=2)
except ValueError as exc:
    assert 'No gene sets' in str(exc)
else:
    raise AssertionError('constant row still counted towards gene-set size')
try:
    run_gsva(constant.iloc[:2].assign(x=[0., 1.], y=[0., 1.], z=[0., 1.]), gene_sets={'t':['a']}, min_gene_set_size=1)
except ValueError as exc:
    assert 'Less than two rows' in str(exc)
else:
    raise AssertionError('accepted fewer than two nonconstant rows')
"""
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        env["PYTHONNOUSERSITE"] = "1"
        proc = subprocess.run([sys.executable, "-B", "-c", code], env=env,
                              capture_output=True, text=True, timeout=30)
        self.assertEqual(proc.returncode, 0, proc.stderr)

    @unittest.skipUnless(importlib.util.find_spec('gseapy'), 'optional gseapy backend not installed')
    def test_pipeline(self):
        from sctidy.core.pipeline import exec_pipeline
        ns = {"expression": self.expression, "sets": self.sets, "run_gsva": run_gsva}
        exec_pipeline("result = expression >>> run_gsva(gene_sets=sets, min_gene_set_size=2, max_gene_set_size=4)", namespace=ns)
        pd.testing.assert_frame_equal(ns["result"], run_gsva(self.expression, gene_sets=self.sets, min_gene_set_size=2, max_gene_set_size=4))


if __name__ == "__main__":
    unittest.main()
