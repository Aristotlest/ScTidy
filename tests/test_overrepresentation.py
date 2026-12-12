import math
import tempfile
import importlib.util
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from sctidy.stats.overrepresentation import enrich_gene_sets


class OverrepresentationTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec('gseapy'), 'optional gseapy backend not installed')
    def test_full_family_bh_includes_zero_overlap_and_preserves_query_order(self):
        query = ["b", "a", "b"]
        background = ["a", "b", "c", "d", "e"]
        sets = {"hit": ["a", "b"], "zero": ["c", "d"]}
        result = enrich_gene_sets(
            query, gene_sets=sets, background=background, min_gene_set_size=2, max_gene_set_size=2
        )
        self.assertEqual(result.term_id.tolist(), ["hit", "zero"])
        self.assertEqual(result.overlap.tolist(), [2, 0])
        self.assertEqual(result.genes.tolist(), [("b", "a"), ()])
        self.assertAlmostEqual(result.p_value.iloc[0], 0.1)
        self.assertAlmostEqual(result.fdr.iloc[0], 0.2)
        self.assertEqual(result.fdr.iloc[1], 1.0)
        self.assertEqual(result.query_size.tolist(), [2, 2])
        self.assertEqual(result.background_size.tolist(), [5, 5])
        self.assertEqual(query, ["b", "a", "b"])
        self.assertEqual(background, ["a", "b", "c", "d", "e"])

    @unittest.skipUnless(importlib.util.find_spec('gseapy'), 'optional gseapy backend not installed')
    def test_background_checks_case_identity_and_term_size_bounds(self):
        sets = {"lower": ["a", "b"], "outside": ["a", "x"], "small": ["a"]}
        result = enrich_gene_sets(
            ["a"], gene_sets=sets, background=["a", "b", "c"], min_gene_set_size=1, max_gene_set_size=2
        )
        self.assertEqual(result.term_id.tolist(), ["lower", "outside", "small"])
        self.assertEqual(result.gene_set_size.tolist(), [2, 1, 1])
        with self.assertRaisesRegex(ValueError, "outside background"):
            enrich_gene_sets(["A"], gene_sets=sets, background=["a", "b", "c"])
        with self.assertRaisesRegex(ValueError, "outside background"):
            enrich_gene_sets(["x"], gene_sets=sets, background=["a", "b", "c"])

    @unittest.skipUnless(importlib.util.find_spec('gseapy'), 'optional gseapy backend not installed')
    def test_gmt_matches_mapping_and_empty_family_schema(self):
        mapping = {"term one": ["g1", "g2"], "term two": ["g3", "g4"]}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sets.gmt"
            path.write_text("term one\tdescription\tg1\tg2\nterm two\tdescription\tg3\tg4\n", encoding="utf-8")
            kwargs = dict(gene_list=["g1"], background=["g1", "g2", "g3", "g4"], min_gene_set_size=2)
            pd.testing.assert_frame_equal(enrich_gene_sets(gene_sets=mapping, **kwargs),
                                          enrich_gene_sets(gene_sets=path, **kwargs))
        empty = enrich_gene_sets(["a"], gene_sets={"small": ["a"]},
                                                background=["a", "b"], min_gene_set_size=2)
        self.assertEqual(list(empty.columns), ["term_id", "overlap", "query_size", "gene_set_size",
                                               "background_size", "p_value", "fdr", "genes"])
        self.assertEqual(len(empty), 0)

    @unittest.skipUnless(importlib.util.find_spec('gseapy'), 'optional gseapy backend not installed')
    def test_all_zero_and_exact_numeric_case_ids(self):
        result = enrich_gene_sets(
            ["001", "a"], gene_sets={"upper": ["A"], "numeric": ["1"]},
            background=["001", "1", "a", "A"], min_gene_set_size=1,
        )
        self.assertEqual(result.overlap.tolist(), [0, 0])
        self.assertEqual(result.p_value.tolist(), [1.0, 1.0])
        self.assertEqual(result.fdr.tolist(), [1.0, 1.0])
        self.assertEqual(result.genes.tolist(), [(), ()])
        hit = enrich_gene_sets(
            ["001", "a"], gene_sets={"exact": ["001", "A"]},
            background=["001", "1", "a", "A", "A"], min_gene_set_size=1,
        )
        self.assertEqual(hit.genes.iloc[0], ("001",))
        self.assertEqual(hit.background_size.iloc[0], 4)
        self.assertAlmostEqual(hit.p_value.iloc[0], 5 / 6)

    @unittest.skipUnless(importlib.util.find_spec('gseapy'), 'optional gseapy backend not installed')
    def test_size_after_intersection_and_gmt_errors(self):
        result = enrich_gene_sets(
            ["a"], gene_sets={"out": ["a", "x"], "in": ["a", "b", "b"]},
            background=["a", "b"], min_gene_set_size=2, max_gene_set_size=2,
        )
        self.assertEqual(result.term_id.tolist(), ["in"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.gmt"
            for text in ("t\tdesc\ta\nt\tdesc\tb\n", "t\n"):
                path.write_text(text)
                with self.subTest(text=text), self.assertRaises(ValueError):
                    enrich_gene_sets(["a"], gene_sets=path,
                                                    background=["a", "b"], min_gene_set_size=1)
            # As clusterProfiler read.gmt: empty fields and blank lines are not genes; a term
            # without genes is kept empty and then removed by the size bounds.
            path.write_text("t\tdesc\ta\t\tb\t\n\ne\tdesc\n \tdesc\ta\n")
            with self.assertRaises(ValueError):          # blank term name
                enrich_gene_sets(["a"], gene_sets=path, background=["a", "b"], min_gene_set_size=1)
            path.write_text("t\tdesc\ta\t\tb\t\n\ne\tdesc\n")
            result = enrich_gene_sets(["a"], gene_sets=path, background=["a", "b"],
                                      min_gene_set_size=np.int64(1), max_gene_set_size=math.inf)
            self.assertEqual(result.term_id.tolist(), ["t"])
            self.assertEqual(result.gene_set_size.tolist(), [2])
        for bound in (2.0, True, np.inf * -1):
            with self.subTest(bound=bound), self.assertRaises(ValueError):
                enrich_gene_sets(["a"], gene_sets={"t": ["a"]}, background=["a", "b"],
                                 max_gene_set_size=bound)

    @unittest.skipUnless(importlib.util.find_spec('gseapy'), 'optional gseapy backend not installed')
    def test_independent_scipy_oracle_and_pipeline(self):
        import numpy as np
        from scipy.stats import hypergeom, false_discovery_control
        from sctidy.core.pipeline import exec_pipeline
        query = ["a", "b", "c"]
        sets = {"z": ["d", "e"], "hit": ["a", "b"], "mixed": ["a", "f", "g"]}
        background = list("abcdefghij")
        result = enrich_gene_sets(query, gene_sets=sets, background=background, min_gene_set_size=1)
        expected = hypergeom.sf(np.array([0, 2, 1]) - 1, 10, [2, 2, 3], 3)
        np.testing.assert_allclose(result.p_value, expected)
        np.testing.assert_allclose(result.fdr, false_discovery_control(expected))
        ns = dict(query=query, sets=sets, background=background,
                  enrich_gene_sets=enrich_gene_sets)
        exec_pipeline('result = query >>> enrich_gene_sets(gene_sets=sets, background=background, min_gene_set_size=1)', namespace=ns)
        pd.testing.assert_frame_equal(result, ns['result'])

    def test_input_validation(self):
        common = dict(gene_sets={"t": ["a"]}, background=["a", "b"])
        for query in ([], [" "], [None], [1], "a"):
            with self.subTest(query=query), self.assertRaises((TypeError, ValueError)):
                enrich_gene_sets(query, **common)
        for options in ({"min_gene_set_size": 0}, {"min_gene_set_size": True}, {"min_gene_set_size": 2, "max_gene_set_size": 1}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                enrich_gene_sets(["a"], **common, **options)
        with self.assertRaises(ValueError):
            enrich_gene_sets(["a"], gene_sets={}, background=["a"])


if __name__ == "__main__":
    unittest.main()
