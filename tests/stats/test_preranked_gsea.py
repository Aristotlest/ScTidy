import tempfile
import importlib.util
import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from sctidy.stats.preranked_gsea import run_preranked_gsea


@unittest.skipUnless(importlib.util.find_spec('gseapy'), 'optional gseapy backend not installed')
class PrerankedGseaTests(unittest.TestCase):
    def setUp(self):
        self.ranking = pd.Series(
            [5.0, 4.0, 3.0, 2.0, 1.0, -1.0, -2.0, -3.0, -4.0, -5.0],
            index=["001", "A", "b", "c", "d", "e", "f", "g", "h", "i"],
        )
        self.sets = {"positive": ["001", "A", "b"], "negative": ["g", "h", "i"]}

    def run_gsea(self, ranking=None, sets=None):
        return run_preranked_gsea(
            self.ranking if ranking is None else ranking,
            gene_sets=self.sets if sets is None else sets,
            min_gene_set_size=3, max_gene_set_size=4, n_permutations=100, random_seed=17, n_jobs=1,
        )

    def test_direction_reproducibility_exact_ids_and_input_unchanged(self):
        original = self.ranking.copy()
        first = self.run_gsea()
        second = self.run_gsea()
        pd.testing.assert_frame_equal(first, second)
        pd.testing.assert_series_equal(self.ranking, original)
        self.assertEqual(set(first["Term"]), set(self.sets))
        scores = first.set_index("Term")
        self.assertGreater(float(scores.loc["positive", "ES"]), 0)
        self.assertLess(float(scores.loc["negative", "ES"]), 0)
        self.assertIn("positive", set(first["Term"]))

    def test_numpy_and_infinite_size_bounds(self):
        import math
        import numpy as np
        unbounded = run_preranked_gsea(self.ranking, gene_sets=self.sets, min_gene_set_size=np.int64(3),
                                       max_gene_set_size=math.inf, n_permutations=100, random_seed=17, n_jobs=1)
        pd.testing.assert_frame_equal(unbounded, self.run_gsea())
        with self.assertRaisesRegex(ValueError, "max_gene_set_size"):
            run_preranked_gsea(self.ranking, gene_sets=self.sets, min_gene_set_size=3, max_gene_set_size=3.5)

    def test_ties_warn_and_preserve_original_order(self):
        tied = pd.Series([3.0, 3.0, 2.0, 1.0, -1.0, -2.0], index=list("abcdef"))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.run_gsea(tied, {"top": ["a", "b", "c"], "bottom": ["d", "e", "f"]})
        self.assertTrue(any("tied scores" in str(item.message) for item in caught))

    def test_object_scores_match_float_scores(self):
        object_ranking = self.ranking.astype(object)
        pd.testing.assert_frame_equal(self.run_gsea(object_ranking), self.run_gsea(self.ranking))

    def test_unsafe_power_and_zero_hit_weight_rejected_before_backend(self):
        from unittest.mock import patch

        zero_hits = pd.Series([3, 2, 1, 0, 0, 0, -1, -2, -3, -4], index=list("abcdefghij"))
        with patch("gseapy.gsea.Prerank.run", side_effect=AssertionError("backend must not run")):
            with self.assertRaises(ValueError):
                self.run_gsea(zero_hits, {"zeros": ["d", "e", "f"]})
            with self.assertRaises(ValueError):
                run_preranked_gsea(self.ranking, gene_sets=self.sets, min_gene_set_size=3, max_gene_set_size=4, weight=1e308)
            for scale in (1e200, 1e-200):
                with self.assertRaises(ValueError):
                    run_preranked_gsea(self.ranking * scale, gene_sets=self.sets, min_gene_set_size=3, max_gene_set_size=4, weight=2)

    def test_seed_uses_unsigned_64_bit_range(self):
        for seed in (0, 2**64 - 1):
            run_preranked_gsea(self.ranking, gene_sets=self.sets, min_gene_set_size=3, max_gene_set_size=4, n_permutations=100, random_seed=seed, n_jobs=1)
        for seed in (-1, 2**64):
            with self.assertRaises(ValueError):
                run_preranked_gsea(self.ranking, gene_sets=self.sets, min_gene_set_size=3, max_gene_set_size=4, random_seed=seed)

    def test_gmt_and_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sets.gmt"
            path.write_text("positive\tdesc\t001\tA\tb\nnegative\tdesc\tg\th\ti\n", encoding="utf-8")
            result = self.run_gsea(sets=path)
            self.assertEqual(set(result["Term"]), set(self.sets))
        invalid = [
            pd.Series([1.0, 2.0], index=["a", "a"]),
            pd.Series([1.0, np.nan], index=["a", "b"]),
            pd.Series([1.0, np.inf], index=["a", "b"]),
            pd.Series([True, False], index=["a", "b"]),
            pd.Series([1.0, 2.0], index=["a", ""]),
            pd.Series([1.0], index=["a"]),
        ]
        for ranking in invalid:
            with self.subTest(ranking=ranking), self.assertRaises((TypeError, ValueError)):
                self.run_gsea(ranking)
        with self.assertRaises(ValueError):
            run_preranked_gsea(self.ranking, gene_sets={"all": list(self.ranking.index)}, min_gene_set_size=2)
        with self.assertRaises(ValueError):
            run_preranked_gsea(pd.Series([0.0, 0.0], index=["a", "b"]),
                               gene_sets={"set": ["a"]}, min_gene_set_size=1)


if __name__ == "__main__":
    unittest.main()
