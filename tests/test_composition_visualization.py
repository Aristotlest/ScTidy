"""Plotnine composition contracts over precomputed sample summaries."""
import importlib
import subprocess
import sys
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import plotnine

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sctidy.plotting import visualization as v


def table():
    return pd.DataFrame({
        'sample_id': ['s1', 's1', 's2', 's2', 'empty', 'empty'],
        'group': ['A', 'B', 'A', 'B', 'A', 'B'],
        'proportion': [.6, .4, .25, 0., np.nan, np.nan],
    })


class CompositionPlotTests(unittest.TestCase):
    def test_native_plot_render_and_linear_proportions(self):
        source = table()
        before = source.copy(deep=True)
        plot = v.plot_composition(source)
        self.assertIsInstance(plot, plotnine.ggplot)
        self.assertEqual(plot.data['sample_id'].cat.categories.tolist(), ['s1', 's2', 'empty'])
        self.assertEqual(plot.data['group'].cat.categories.tolist(), ['A', 'B'])
        np.testing.assert_allclose(plot.data['proportion'], [.6, .4, .25, 0., np.nan, np.nan], equal_nan=True)
        self.assertIsInstance(plot.draw(), object)
        pd.testing.assert_frame_equal(source, before)

    def test_requested_orders_colors_and_labels(self):
        plot = v.plot_composition(table(), sample_order=['empty', 's2', 's1'],
                                  group_order=['B', 'A'],
                                  color_values={'A': '#336699', 'B': 'gold'},
                                  title='Composition', legend_position='bottom')
        self.assertEqual(plot.data.sample_id.cat.categories.tolist(), ['empty', 's2', 's1'])
        self.assertEqual(plot.data.group.cat.categories.tolist(), ['B', 'A'])
        plot.draw()

    def test_rejects_invalid_order_colors_duplicates_and_proportions(self):
        for kwargs in [dict(sample_order=['s1']), dict(group_order=['A', 'A']),
                       dict(color_values={'A': 'red'}),
                       dict(color_values={'A': 'bad', 'B': 'blue'})]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                v.plot_composition(table(), **kwargs)
        duplicate = pd.concat([table(), table().iloc[[0]]], ignore_index=True)
        bad = table(); bad.loc[0, 'proportion'] = 1.01
        nonnumeric = table(); nonnumeric['proportion'] = nonnumeric['proportion'].astype(object); nonnumeric.loc[0, 'proportion'] = 'bad'
        boolean = table(); boolean['proportion'] = boolean['proportion'].astype(bool)
        for candidate in [duplicate, bad, nonnumeric, boolean]:
            with self.assertRaises(ValueError):
                v.plot_composition(candidate)

    def test_missing_optional_plotnine_is_lazy(self):
        script = """
import builtins
real = builtins.__import__
def guarded(name, *args, **kwargs):
    if name.split('.')[0] == 'plotnine':
        raise ImportError('blocked plotnine')
    return real(name, *args, **kwargs)
builtins.__import__ = guarded
from sctidy.plotting import visualization
assert callable(visualization.plot_composition)
print('lazy import: PASS')
"""
        result = subprocess.run([sys.executable, '-c', script], cwd=Path(__file__).resolve().parents[1],
                                text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()
