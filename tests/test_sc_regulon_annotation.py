"""Synthetic local-file parser tests and real-backend numeric ORA oracles."""
import ast
import csv
import io
import math
from pathlib import Path
import tempfile
import importlib.util
import unittest

import pandas as pd
from pandas.testing import assert_frame_equal

from sctidy.regulon.annotation import read_pyscenic_regulons, annotate_pyscenic_regulons


class RegulonAnnotationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="sctidy-target-ora-")
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "synthetic.csv"
        self.sets = {"hit": ["a", "b"], "mixed": ["a", "c"], "zero": ["d", "e"]}
        self.background = list("abcde")
        self.targets = pd.DataFrame({"regulon": ["TF(+)"] * 3 + ["TF(-)"] * 2,
                                     "target": ["b", "a", "b", "b", "a"]})

    def write(self, rows):
        with self.path.open("w", encoding="utf-8-sig", newline="") as handle:
            csv.writer(handle).writerows(rows)
        return self.path

    def ctx(self, targets="[('a', 1)]", context="{'activating'}", tf="TF", motif="m1"):
        return self.write([["", "", "Enrichment", "Enrichment"],
            ["", "", "Context", "TargetGenes"], ["TF", "MotifID", "", ""],
            [tf, motif, context, targets]])

    def ora(self, targets=None, **kwargs):
        options = dict(gene_sets=self.sets, background=self.background,
                       min_target_genes=1, min_gene_set_size=2, max_gene_set_size=2)
        options.update(kwargs)
        return annotate_pyscenic_regulons(self.targets if targets is None else targets, **options)

    @unittest.skipUnless(importlib.util.find_spec('gseapy'), 'optional gseapy backend not installed')
    def test_real_backend_numeric_oracle_independent_signed_families(self):
        result = self.ora()
        for name, block in result.groupby("regulon", sort=False):
            self.assertEqual(block.term_id.tolist(), ["hit", "mixed", "zero"])
            for actual, expected in zip(block.p_value, [.1, .7, 1.]):
                self.assertAlmostEqual(actual, expected)
            for actual, expected in zip(block.fdr, [.3, 1., 1.]):
                self.assertAlmostEqual(actual, expected)
            self.assertEqual(block.query_size.tolist(), [2] * 3)
            self.assertEqual(block.genes.tolist(), [("b", "a"), ("a",), ()])
            self.assertEqual(block.n_terms_tested.tolist(), [3] * 3)
            self.assertEqual(block.n_target_edges.tolist(), [3 if name == "TF(+)" else 2] * 3)
        denominator = math.comb(5, 2)
        self.assertEqual(math.comb(2, 2) * math.comb(3, 0) / denominator, .1)
        self.assertEqual((math.comb(2, 1) * math.comb(3, 1) + 1) / denominator, .7)
        weighted = self.targets.assign(weight=[-9, 0, 100, 3, -4])
        assert_frame_equal(result, self.ora(weighted))

    @unittest.skipUnless(importlib.util.find_spec('gseapy'), 'optional gseapy backend not installed')
    def test_ctx_occurrences_sign_priority_and_membership_union(self):
        rows = [["", "", "Enrichment", "Enrichment"], ["", "", "Context", "TargetGenes"],
                ["TF", "MotifID", "", ""],
                ["TF_extended", "m1", "{'activating', 'z', 'z'}", "[('b', -2), ('b', 0)]"],
                ["TF_extended", "m2", "frozenset(['other'])", "(('a', np.float32(+1.5)),)"],
                ["TF_extended", "m3", "{'activating', 'repressing'}", "[['c', np.float64(-3)]]"]]
        result = read_pyscenic_regulons(self.write(rows))
        self.assertEqual(result.regulon.tolist(), ["TF_extended(+)"] * 3 + ["TF_extended(-)"])
        self.assertEqual(result.weight.tolist(), [-2, 0, 1.5, -3])
        self.assertEqual(result.context.tolist()[0], ("activating", "z"))
        self.assertEqual(result.source_row.tolist(), [1, 1, 2, 3])
        self.assertEqual(result.target_position.tolist(), [1, 2, 1, 1])
        annotated = self.ora(result)
        self.assertEqual(annotated.iloc[0].n_target_edges, 3)
        self.assertEqual(annotated.iloc[0].n_targets, 2)
        self.assertEqual(annotated.iloc[0].genes, ("b", "a"))

    def test_flat_and_ctx_flat_exact_ids_and_optional_columns(self):
        keys = ["NA", "001", "调控_extended(-)"]
        result = read_pyscenic_regulons(self.write([["TF", "target"]] + [[key, key] for key in keys]), format="flat")
        self.assertEqual(result.regulon.tolist(), keys)
        self.assertEqual(result.target.tolist(), keys)
        self.assertTrue(result.weight.isna().all())
        self.assertEqual(result.context.tolist(), [()] * 3)
        self.assertEqual(result.motif_id.tolist(), [None] * 3)
        result = read_pyscenic_regulons(self.write([["TF", "Context", "TargetGenes"],
            ["调控", "set()", "[('001', -1), ('NA', 0)]"]]), format="ctx_flat")
        self.assertEqual(result.regulon.tolist(), ["调控(+)"] * 2)
        self.assertEqual(result.target.tolist(), ["001", "NA"])
        self.assertIsNone(result.iloc[0].motif_id)
        result = read_pyscenic_regulons(self.write([["TF", "target", "importance", "MotifID"],
            ["TF(-)", " a ", "-0.25", "NA"]]), format="flat")
        self.assertEqual(result.iloc[0].target, " a ")
        self.assertEqual(result.iloc[0].weight, -.25)
        self.assertEqual(result.iloc[0].tf, "TF(-)")

    def test_header_only_typed_empty_all_formats(self):
        cases = {"flat": [["TF", "target"]], "ctx_flat": [["TF", "Context", "TargetGenes"]],
                 "ctx": [["", "", "Enrichment", "Enrichment"], ["", "", "Context", "TargetGenes"],
                         ["TF", "MotifID", "", ""]]}
        for format, rows in cases.items():
            with self.subTest(format=format):
                result = read_pyscenic_regulons(self.write(rows), format=format)
                self.assertTrue(result.empty)
                self.assertEqual(list(result), ["regulon", "tf", "target", "weight", "context", "motif_id", "source_row", "target_position"])
                self.assertEqual(str(result.weight.dtype), "float64")
                self.assertEqual(str(result.source_row.dtype), "int64")

    def test_strict_headers_width_and_no_guessing(self):
        bad = [[], [["TF", "target"]],
            [["", "", "Enrichment", "Enrichment"], ["", "", "Context", "TargetGenes"]],
            [["junk"], ["TF", "target"], ["a", "b"]],
            [["", "", "Other", "Enrichment"], ["", "", "Context", "TargetGenes"], ["TF", "MotifID", "", ""]],
            [["", "", "Enrichment", "Enrichment", "Enrichment"], ["", "", "Context", "TargetGenes", "Context"], ["TF", "MotifID", "", "", ""]],
            [["", "", "Enrichment", "Enrichment"], ["", "", "Context", "TargetGenes"], ["TF", "MotifID", "extra", ""]]]
        for rows in bad:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                read_pyscenic_regulons(self.write(rows))
        for rows in ([["TF", "target", "target"]], [["TF", "target"], ["a"]],
                     [["TF", "target"], ["a", "b", "c"]], [["TF", "target", ""]]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                read_pyscenic_regulons(self.write(rows), format="flat")
        for tf, motif in (("TF(+)", "m"), ("TF(-)", "m"), (" ", "m"), ("TF", ""), ("TF", " ")):
            with self.subTest(tf=tf, motif=motif), self.assertRaises(ValueError):
                read_pyscenic_regulons(self.ctx(tf=tf, motif=motif))

    def test_target_literals_reject_payloads_without_execution(self):
        marker = Path(self.temp.name) / "must-not-exist"
        payload = f"__import__('pathlib').Path({str(marker)!r}).touch()"
        invalid = ["[]", "()", "{}", "[('a',)]", "[('a',1,2)]", "[(1, 1)]", "[('', 1)]", "[(' ', 1)]",
            "[('a', True)]", "[('a', NaN)]", "[('a', Inf)]", "[('a', 1e309)]", "[('a', 10**400)]",
            "[('a', " + "9" * 400 + ")]", "[('a', 1+2)]", "[('a', --1)]", "[('a', np.float16(1))]",
            "[('a', np.float64(np.float32(1)))]", "[('a', np.float64(x=1))]", "[('a', np.x.float64(1))]",
            "[('a', [1][0])]", "[x for x in []]", "[*[]]", payload,
            f"[('a', np.float64({payload}))]"]
        for text in invalid:
            with self.subTest(text=text[:60]), self.assertRaises(ValueError) as error:
                read_pyscenic_regulons(self.ctx(targets=text))
            self.assertNotIn(payload, str(error.exception))
        self.assertFalse(marker.exists())

    def test_context_whitelist_and_empty_sign(self):
        for context in ("set()", "frozenset()", "set([])", "frozenset(())", "set(set())"):
            if context == "set(set())":
                with self.assertRaises(ValueError):
                    read_pyscenic_regulons(self.ctx(context=context))
            else:
                self.assertEqual(read_pyscenic_regulons(self.ctx(context=context)).iloc[0].regulon, "TF(+)")
        for text in ("[]", "{}", "{' '} ", "{1}", "{{'a'}}", "set(x=[])", "set([], [])", "set([*[]])",
                     "np.set([])", "{x for x in []}", "frozenset([set()])", "__import__('os')"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                read_pyscenic_regulons(self.ctx(context=text))

    def test_flat_explicit_invalid_weights_and_ids(self):
        for weight in ("", "NaN", "Inf", "-Inf", "1e309", "True", "1/2"):
            with self.subTest(weight=weight), self.assertRaises(ValueError):
                read_pyscenic_regulons(self.write([["TF", "target", "importance"], ["TF", "a", weight]]), format="flat")
        for row in (["", "a"], ["TF", " "], [" ", "a"]):
            with self.assertRaises(ValueError):
                read_pyscenic_regulons(self.write([["TF", "target"], row]), format="flat")

    def test_budget_boundaries_and_global_csv_limit_unchanged(self):
        path = self.ctx(targets="[('a', 1), ('a', 1)]")
        size = path.stat().st_size
        self.assertEqual(len(read_pyscenic_regulons(path, max_file_bytes=size, max_edges=2)), 2)
        for kwargs in ({"max_file_bytes": size - 1}, {"max_edges": 1}, {"max_ast_nodes": 1}, {"max_ast_depth": 3}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                read_pyscenic_regulons(path, **kwargs)
        text = "[('a', 1)]"
        tree = ast.parse(text, mode="eval")
        nodes = len(list(ast.walk(tree)))
        def depth(node):
            return 1 + max((depth(child) for child in ast.iter_child_nodes(node)), default=0)
        maximum = max(nodes, len(list(ast.walk(ast.parse("set()", mode="eval")))))
        path = self.ctx(targets=text, context="set()")
        self.assertEqual(len(read_pyscenic_regulons(path, max_ast_nodes=maximum, max_ast_depth=depth(tree))), 1)
        with self.assertRaises(ValueError):
            read_pyscenic_regulons(path, max_ast_nodes=nodes - 1)
        with self.assertRaises(ValueError):
            read_pyscenic_regulons(path, max_ast_depth=depth(tree) - 1)
        path = self.write([["TF", "target"], ["调" * 4, "a"]])
        self.assertEqual(len(read_pyscenic_regulons(path, format="flat", max_field_bytes=12)), 1)
        with self.assertRaises(ValueError):
            read_pyscenic_regulons(path, format="flat", max_field_bytes=11)
        current = csv.field_size_limit()
        self.write([["TF", "target"], ["TF", "a" * (current + 1)]])
        with self.assertRaisesRegex(ValueError, "stdlib csv.field_size_limit"):
            read_pyscenic_regulons(self.path, format="flat", max_field_bytes=current * 4)
        self.assertEqual(csv.field_size_limit(), current)

    def test_quoted_logical_records_and_brackets_inside_strings(self):
        result = read_pyscenic_regulons(self.write([["TF", "target"], ["T\nF", "a"], ["TF", "b"]]), format="flat")
        self.assertEqual(result.source_row.tolist(), [1, 2])
        self.assertEqual(result.tf.tolist()[0], "T\nF")
        result = read_pyscenic_regulons(self.ctx(targets="[('(((([[{{', 1)]"))
        self.assertEqual(result.iloc[0].target, "(((([[{{")
        for text in ("[" * 10000, "[('a',", "bad sensitive payload"):
            with self.assertRaises(ValueError) as error:
                read_pyscenic_regulons(self.ctx(targets=text))
            self.assertNotIn(text, str(error.exception))
        self.path.write_bytes(b'TF,target\n"broken,a\n')
        with self.assertRaises(ValueError):
            read_pyscenic_regulons(self.path, format="flat")

    def test_paths_encoding_and_all_options_validate(self):
        for path in (None, b"file.csv", io.StringIO("TF,target"), 1, "https://example.invalid/a", "", self.temp.name):
            with self.subTest(path=str(path)), self.assertRaises((TypeError, ValueError)):
                read_pyscenic_regulons(path)
        self.path.write_bytes(b"TF,target\nTF,\xff\n")
        with self.assertRaisesRegex(ValueError, "UTF-8"):
            read_pyscenic_regulons(self.path, format="flat")
        for name in ("max_file_bytes", "max_field_bytes", "max_ast_nodes", "max_ast_depth", "max_edges"):
            for value in (False, 0, -1, 1.5, None):
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    read_pyscenic_regulons("/nonexistent", **{name: value})
        for format in (None, [], "auto", "tsv"):
            with self.assertRaises(ValueError):
                read_pyscenic_regulons("/nonexistent", format=format)

    @unittest.skipUnless(importlib.util.find_spec('gseapy'), 'optional gseapy backend not installed')
    def test_annotation_placeholder_vs_real_zero_and_typed_empty(self):
        small = self.ora(min_target_genes=3)
        self.assertEqual(small.eligibility_reason.tolist(), ["below_min_target_genes"] * 2)
        self.assertTrue(small.p_value.isna().all())
        self.assertTrue(small.overlap.isna().all())
        self.assertEqual(small.genes.tolist(), [None, None])
        self.assertEqual(small.n_target_edges.tolist(), [3, 2])
        no_terms = self.ora(min_gene_set_size=3, max_gene_set_size=3)
        self.assertEqual(no_terms.eligibility_reason.tolist(), ["no_size_eligible_terms"] * 2)
        self.assertTrue(no_terms.fdr.isna().all())
        self.assertEqual(no_terms.n_terms_tested.tolist(), [0, 0])
        zero = self.ora().iloc[2]
        self.assertEqual((zero.overlap, zero.p_value, zero.fdr, zero.genes), (0, 1., 1., ()))
        self.assertIsNone(zero.eligibility_reason)
        for result in (small, no_terms, self.ora(regulon_names=[]), self.ora(self.targets.iloc[:0])):
            for col in ("n_target_edges", "n_targets", "n_terms_tested", "overlap", "query_size", "gene_set_size", "background_size"):
                self.assertEqual(str(result[col].dtype), "Int64")
            self.assertEqual(str(result.p_value.dtype), "float64")
            self.assertEqual(list(result), list(self.ora()))
        self.assertTrue(self.ora(regulon_names=[]).empty)

    def test_annotation_all_validation_even_empty_selection_or_small(self):
        invalid = [dict(background=None), dict(background=[]), dict(background="abcde"),
            dict(background={"a": 1}), dict(background=[1]), dict(background=[" "]),
            dict(gene_sets=None), dict(gene_sets="sets.gmt"), dict(gene_sets={}),
            dict(gene_sets={" ": []}), dict(gene_sets={1: []}), dict(gene_sets={"x": "a"}),
            dict(gene_sets={"x": [1]}), dict(gene_sets={"x": None}),
            dict(min_target_genes=True), dict(min_target_genes=0), dict(min_gene_set_size=False),
            dict(min_gene_set_size=0), dict(max_gene_set_size=1), dict(max_gene_set_size=2.5), dict(max_gene_set_size=True)]
        for selection in ([], None):
            for kwargs in invalid:
                with self.subTest(kwargs=kwargs, selection=selection), self.assertRaises((ValueError, TypeError)):
                    self.ora(regulon_names=selection, **kwargs)
        for selection in ([], ["TF(+)"]):
            outside = pd.concat([self.targets, pd.DataFrame({"regulon": ["other"], "target": ["outside"]})], ignore_index=True)
            with self.assertRaisesRegex(ValueError, "outside background"):
                self.ora(outside, regulon_names=selection, min_target_genes=100)
        for targets in (None, {"regulon": [], "target": []}, "file.csv"):
            with self.assertRaises(TypeError):
                annotate_pyscenic_regulons(targets, gene_sets=self.sets, background=self.background)
        for targets in (pd.DataFrame([["TF", "a", "b"]], columns=["regulon", "target", "target"]),
                        pd.DataFrame({"regulon": [1], "target": ["a"]}),
                        pd.DataFrame({"regulon": ["TF"], "target": [1]}),
                        pd.DataFrame({"regulon": [" "], "target": ["a"]}),
                        pd.DataFrame({"regulon": ["TF"], "target": [None]})):
            with self.assertRaises(ValueError):
                self.ora(targets, regulon_names=[])

    @unittest.skipUnless(importlib.util.find_spec('gseapy'), 'optional gseapy backend not installed')
    def test_single_use_iterables_selection_and_term_background_size(self):
        result = self.ora(background=(g for g in "abcdea"), gene_sets={term: (g for g in genes + genes)
                          for term, genes in self.sets.items()}, regulon_names=(n for n in ["TF(-)", "TF(+)", "TF(-)"]))
        self.assertEqual(result.regulon.tolist(), ["TF(-)"] * 3 + ["TF(+)"] * 3)
        self.assertEqual(result.background_size.tolist(), [5] * 6)
        for names in (["TF(+)" , "unknown"], ["TF"], "TF(+)", {"TF(+)": 1}, [1]):
            with self.assertRaises((ValueError, TypeError)):
                self.ora(regulon_names=names)
        result = self.ora(gene_sets={"hit": ["a", "b", "outside"], "empty": [], "too_small": ["a"]})
        self.assertEqual(result.term_id.tolist(), ["hit", "hit"])
        self.assertEqual(result.gene_set_size.tolist(), [2, 2])

    @unittest.skipUnless(importlib.util.find_spec('gseapy'), 'optional gseapy backend not installed')
    def test_input_attrs_and_extra_objects_ignored_and_output_isolated(self):
        class NoCopy:
            def __deepcopy__(self, memo):
                raise AssertionError("unselected object copied")
        targets = self.targets.copy()
        targets["regulon"] = targets.regulon.astype("category")
        targets["metadata"] = [NoCopy()] * len(targets)
        before_ids = targets["regulon"].array.tolist(), targets["target"].array.tolist()
        targets.attrs["opaque"] = NoCopy()
        result = self.ora(targets)
        self.assertEqual(result.attrs, {})
        result.loc[0, "regulon"] = "changed"
        plain = pd.DataFrame(targets, copy=False)
        self.assertEqual((plain["regulon"].array.tolist(), plain["target"].array.tolist()), before_ids)
        self.assertEqual(str(targets.dtypes["regulon"]), "category")
        self.assertIn("opaque", targets.attrs)

    @unittest.skipUnless(importlib.util.find_spec('gseapy'), 'optional gseapy backend not installed')
    def test_pipeline_direct_equivalence(self):
        from sctidy.core.pipeline import exec_pipeline
        namespace = dict(targets=self.targets, gene_sets=self.sets, background=self.background,
                         annotate_pyscenic_regulons=annotate_pyscenic_regulons)
        exec_pipeline("result = targets >>> annotate_pyscenic_regulons(gene_sets=gene_sets, background=background, min_target_genes=1, min_gene_set_size=2, max_gene_set_size=2)", namespace)
        assert_frame_equal(namespace["result"], self.ora())


if __name__ == "__main__":
    unittest.main()
